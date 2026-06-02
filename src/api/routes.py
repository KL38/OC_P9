"""HTTP routes for the RAG API: /ask, /ask/stream, /rebuild, /metadata.

The chain, vectorstore and llm are initialised once at startup (see
``main.lifespan``) and injected via ``deps`` providers. ``/rebuild`` is the only
endpoint that mutates application state, and it is protected by ``require_admin``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from src.api.deps import get_chain, get_llm, get_vectorstore, require_admin
from src.api.schemas import (
    AskRequest,
    AskResponse,
    MetadataResponse,
    RebuildRequest,
    RebuildResponse,
)
from src.rag.chain import DEFAULT_RERANKER_MODEL, build_rag_chain
from src.rag.documents import events_to_documents
from src.rag.embeddings import DEFAULT_MODEL as EMBEDDING_MODEL
from src.rag.index import build_index, refresh_index

logger = logging.getLogger(__name__)

# Geographic scope of the POC corpus (brief: a single city of our choice).
LOCATION = "Lyon"

router = APIRouter()


def parquet_snapshot_date(path: Path | str) -> str:
    """Return the parquet's last-modified date as ``YYYY-MM-DD`` (UTC).

    Falls back to ``"unknown"`` if the file is missing — keeps ``/metadata``
    answering even before the first index build.
    """
    try:
        mtime = Path(path).stat().st_mtime
    except OSError:
        return "unknown"
    return datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d")


def _select_chain(
    request: Request, default_chain: Runnable, use_reranker: bool
) -> Runnable:
    """Pick the reranked chain when requested and available, else the fast one.

    ``default_chain`` is the FAISS-only chain injected by ``get_chain``. The
    reranked chain only exists on ``app.state`` when the cross-encoder loaded at
    startup; if it didn't (``reranker_loaded`` False), the fast chain is returned
    whatever the request asks, so a missing model degrades gracefully.
    """
    if use_reranker and getattr(request.app.state, "reranker_loaded", False):
        return getattr(request.app.state, "chain_reranked", default_chain)
    return default_chain


@router.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest, request: Request, chain: Runnable = Depends(get_chain)
) -> AskResponse:
    """Answer a single question from the indexed events (no chat history)."""
    chain = _select_chain(request, chain, req.use_reranker)
    start = time.perf_counter()
    answer = chain.invoke({"question": req.question})
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return AskResponse(answer=answer, elapsed_ms=elapsed_ms)


@router.post("/ask/stream")
def ask_stream(
    req: AskRequest, request: Request, chain: Runnable = Depends(get_chain)
) -> StreamingResponse:
    """Stream the answer token-by-token as Server-Sent Events.

    Each chunk is JSON-encoded inside the ``data:`` field so that newline-only
    chunks (e.g. the blank line between Markdown bullets) survive transport — a
    raw ``data: {chunk}`` framing would let those newlines be mistaken for the
    SSE event separator and get dropped. A final ``data: [DONE]`` sentinel marks
    completion.
    """
    chain = _select_chain(request, chain, req.use_reranker)

    def event_stream() -> Iterator[str]:
        for chunk in chain.stream({"question": req.question}):
            if chunk:
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/rebuild", response_model=RebuildResponse, dependencies=[Depends(require_admin)])
def rebuild(req: RebuildRequest, request: Request) -> RebuildResponse:
    """Rebuild or incrementally refresh the FAISS index (admin only, synchronous).

    Reads the events parquet, re-indexes via Mistral embeddings, then swaps the
    live vectorstore and chain held on ``app.state`` so subsequent requests use
    the fresh index.
    """
    state = request.app.state
    parquet_path: Path = state.parquet_path
    index_dir: Path = state.index_dir

    logger.info("Rebuild requested (force=%s) from %s", req.force, parquet_path)
    df = pd.read_parquet(parquet_path)
    documents = events_to_documents(df)

    start = time.perf_counter()
    if req.force:
        vectorstore = build_index(documents, state.embeddings, index_dir)
        mode, n_added, n_updated, n_deleted = "rebuild", len(documents), 0, 0
    else:
        vectorstore, n_added, n_updated, n_deleted = refresh_index(
            documents, state.embeddings, index_dir
        )
        mode = "incremental"
    elapsed_s = round(time.perf_counter() - start, 2)

    # Swap live state so following requests hit the fresh index.
    state.vectorstore = vectorstore
    state.snapshot_date = parquet_snapshot_date(parquet_path)
    state.chain = build_rag_chain(vectorstore, state.llm, use_reranker=False)
    state.chain_reranked = (
        build_rag_chain(vectorstore, state.llm, use_reranker=True)
        if state.reranker_loaded
        else state.chain
    )
    logger.info(
        "Rebuild done (%s): +%d ~%d -%d in %.2fs",
        mode, n_added, n_updated, n_deleted, elapsed_s,
    )
    return RebuildResponse(
        mode=mode,
        n_added=n_added,
        n_updated=n_updated,
        n_deleted=n_deleted,
        elapsed_s=elapsed_s,
    )


@router.get("/metadata", response_model=MetadataResponse)
def metadata(
    request: Request,
    vectorstore: FAISS = Depends(get_vectorstore),
    llm: BaseChatModel = Depends(get_llm),
) -> MetadataResponse:
    """Corpus identity card + active model config (also a healthcheck target).

    ``snapshot_date`` and ``reranker_loaded`` are read from ``app.state`` (set at
    startup and refreshed by ``/rebuild``); the rest is derived from the live
    vectorstore, the chat model and the module-level model constants.
    """
    state = request.app.state
    return MetadataResponse(
        status="ok",
        n_events=len(vectorstore.index_to_docstore_id),
        location=LOCATION,
        snapshot_date=getattr(state, "snapshot_date", "unknown"),
        embedding_model=EMBEDDING_MODEL,
        llm_model=getattr(llm, "model", "unknown"),
        reranker_model=DEFAULT_RERANKER_MODEL,
        reranker_loaded=getattr(state, "reranker_loaded", False),
    )
