"""LCEL RAG chain — retriever + grounded prompt + Mistral chat model.

The chain takes a dict ``{"question": "..."}`` and returns the answer string.
Both ``invoke`` and ``stream`` are supported (preparation for the FastAPI
streaming endpoint in step 5).

The retriever can optionally be wrapped by a cross-encoder reranker
(``BAAI/bge-reranker-v2-m3`` by default) — see ``build_retriever`` and the
``use_reranker`` flag on ``build_rag_chain``.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from operator import itemgetter
from typing import Any

from dotenv import load_dotenv
from langchain_classic.retrievers.contextual_compression import (
    ContextualCompressionRetriever,
)
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.rate_limiters import BaseRateLimiter
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_mistralai import ChatMistralAI

from src.rag.prompts import build_prompt_template

# Load .env once at import time. Re-reading on every get_llm() call would do
# unnecessary file I/O inside a long-running FastAPI process (step 5).
load_dotenv()

DEFAULT_MODEL = "mistral-large-latest"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

logger = logging.getLogger(__name__)


def get_llm(
    model: str = DEFAULT_MODEL,
    temperature: float | None = None,
    rate_limiter: BaseRateLimiter | None = None,
) -> ChatMistralAI:
    """Return a ChatMistralAI instance.

    Temperature is read from MISTRAL_TEMPERATURE env var if not passed,
    falling back to 0.0 for reproducibility with Ragas (step 5).

    An optional ``rate_limiter`` throttles outgoing requests. It is left None in
    the API (no artificial slow-down for users) and set by the Ragas evaluation
    script to stay within the Mistral free-tier request rate.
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
    return ChatMistralAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
        rate_limiter=rate_limiter,
    )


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


@lru_cache(maxsize=4)
def get_cross_encoder(
    model_name: str = DEFAULT_RERANKER_MODEL,
    device: str | None = None,
) -> HuggingFaceCrossEncoder:
    """Lazy-singleton wrapper around HuggingFaceCrossEncoder.

    The first call downloads the model (~2.3 GB for bge-reranker-v2-m3) into
    the HuggingFace cache and instantiates it; subsequent calls in the same
    process return the same instance. Cache size of 4 covers test fakes and
    an occasional A/B comparison.

    When ``device`` is left to its default (``None``), CUDA is used if a GPU
    is available, otherwise CPU. Explicit ``"cpu"`` or ``"cuda"`` strings
    override the autodetection — useful for benchmarking or for aligning a
    Docker CPU runtime with the development environment.
    """
    import torch  # local import — keeps module import fast for non-reranker paths

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Loading cross-encoder model: %s on device=%s", model_name, resolved_device
    )
    return HuggingFaceCrossEncoder(
        model_name=model_name,
        model_kwargs={"device": resolved_device},
    )


def build_retriever(
    vectorstore: FAISS,
    k: int = 5,
    fetch_k: int = 100,
    future_only: bool = True,
    use_reranker: bool = True,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
) -> BaseRetriever:
    """Build a retriever, optionally wrapped by a cross-encoder reranker.

    - Without a reranker (``use_reranker=False``): FAISS fetches ``fetch_k``
      candidates, applies the optional future-only filter, returns the top-``k``
      docs sorted by vector similarity.
    - With a reranker (default): FAISS fetches ``fetch_k`` candidates and the
      base retriever returns all of them that pass the filter (up to
      ``fetch_k``). The cross-encoder then scores each (query, doc) pair and
      keeps the top-``k``. Over-fetching gives the reranker a wide enough pool
      to rescue documents that vector similarity mis-ranked on noisy queries.
    """
    base_search_k = fetch_k if use_reranker else k
    search_kwargs: dict[str, Any] = {"k": base_search_k, "fetch_k": fetch_k}
    if future_only:
        search_kwargs["filter"] = _future_only_filter
    base_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    if not use_reranker:
        return base_retriever

    compressor = CrossEncoderReranker(
        model=get_cross_encoder(reranker_model),
        top_n=k,
    )
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )


def build_rag_chain(
    vectorstore: FAISS,
    llm: BaseChatModel,
    k: int = 5,
    fetch_k: int = 100,
    future_only: bool = True,
    use_reranker: bool = True,
    reranker_model: str = DEFAULT_RERANKER_MODEL,
) -> Runnable:
    """Build a grounded RAG chain (LCEL) ready to invoke or stream.

    The chain expects ``{"question": "..."}`` as input and returns a string.
    When future_only is True, the retriever filters events whose
    lastdate_end_ts >= now(UTC) at the moment of each invocation.

    When use_reranker is True (default), a cross-encoder reranks the FAISS
    candidate pool before the top-``k`` docs reach the LLM context.
    """
    retriever = build_retriever(
        vectorstore=vectorstore,
        k=k,
        fetch_k=fetch_k,
        future_only=future_only,
        use_reranker=use_reranker,
        reranker_model=reranker_model,
    )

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
