"""LCEL RAG chain — retriever + grounded prompt + Mistral chat model.

The chain takes a dict ``{"question": "..."}`` and returns the answer string.
Both ``invoke`` and ``stream`` are supported (preparation for the FastAPI
streaming endpoint in step 5).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from operator import itemgetter
from typing import Any

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_mistralai import ChatMistralAI

from src.rag.prompts import build_prompt_template

# Load .env once at import time. Re-reading on every get_llm() call would do
# unnecessary file I/O inside a long-running FastAPI process (step 5).
load_dotenv()

DEFAULT_MODEL = "mistral-large-latest"
DEFAULT_TEMPERATURE = 0.0

logger = logging.getLogger(__name__)


def get_llm(
    model: str = DEFAULT_MODEL,
    temperature: float | None = None,
) -> ChatMistralAI:
    """Return a ChatMistralAI instance.

    Temperature is read from MISTRAL_TEMPERATURE env var if not passed,
    falling back to 0.0 for reproducibility with Ragas (step 5).
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY is missing. Create a .env file at the project root "
            "with: MISTRAL_API_KEY=<your_key>"
        )

    if temperature is None:
        env_value = os.getenv("MISTRAL_TEMPERATURE")
        temperature = float(env_value) if env_value is not None else DEFAULT_TEMPERATURE

    logger.info("Loading Mistral chat model: %s (temperature=%s)", model, temperature)
    return ChatMistralAI(model=model, temperature=temperature, api_key=api_key)


def format_docs(docs: list[Document]) -> str:
    """Concatenate documents for LLM context, appending the citable source URL.

    Returns an empty string when ``docs`` is empty (no retriever hits).
    A missing or invalid ``canonicalurl`` is rendered as ``n/a``.
    """
    parts: list[str] = []
    for doc in docs:
        url = doc.metadata.get("canonicalurl") or "n/a"
        parts.append(f"{doc.page_content}\n[Source: {url}]")
    return "\n\n---\n\n".join(parts)


def _future_only_filter(metadata: dict[str, Any]) -> bool:
    """Re-read the clock on each call so 'today' tracks long-running processes.

    Events with a missing ``lastdate_end_ts`` are excluded and a warning is
    logged: silent exclusion would make data-quality issues impossible to
    diagnose downstream.
    """
    ts = metadata.get("lastdate_end_ts")
    if ts is None:
        logger.warning(
            "Event %s dropped by future_only filter: lastdate_end_ts is None",
            metadata.get("uid", "<no-uid>"),
        )
        return False
    return ts >= datetime.now(timezone.utc).timestamp()


def _current_date_str(_input: Any) -> str:
    """Return today's date as YYYY-MM-DD in UTC, evaluated at invocation time."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def build_rag_chain(
    vectorstore: FAISS,
    llm: BaseChatModel,
    k: int = 5,
    fetch_k: int = 50,
    future_only: bool = True,
) -> Runnable:
    """Build a grounded RAG chain (LCEL) ready to invoke or stream.

    The chain expects ``{"question": "..."}`` as input and returns a string.
    When future_only is True, the retriever filters events whose
    lastdate_end_ts >= now(UTC) at the moment of each invocation.
    """
    search_kwargs: dict[str, Any] = {"k": k, "fetch_k": fetch_k}
    if future_only:
        search_kwargs["filter"] = _future_only_filter
    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    prompt = build_prompt_template()

    chain = (
        {
            "context": itemgetter("question") | retriever | RunnableLambda(format_docs),
            "question": itemgetter("question"),
            "today": RunnableLambda(_current_date_str),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain
