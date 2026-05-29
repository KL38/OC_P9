"""HTTP routes for the RAG API: /ask, /ask/stream, /rebuild, /health.

The chain, vectorstore and llm are initialised once at startup (see
``main.lifespan``) and injected via ``deps`` providers. ``/rebuild`` is the only
endpoint that mutates application state, and it is protected by ``require_admin``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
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
    HealthResponse,
    RebuildRequest,
    RebuildResponse,
)
from src.rag.chain import build_rag_chain
from src.rag.documents import events_to_documents
from src.rag.index import build_index, refresh_index

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, chain: Runnable = Depends(get_chain)) -> AskResponse:
    """Answer a single question from the indexed events (no chat history)."""
    start = time.perf_counter()
    answer = chain.invoke({"question": req.question})
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    return AskResponse(answer=answer, elapsed_ms=elapsed_ms)


@router.post("/ask/stream")
def ask_stream(req: AskRequest, chain: Runnable = Depends(get_chain)) -> StreamingResponse:
    """Stream the answer token-by-token as Server-Sent Events.

    Each SSE message carries one chunk; a final ``data: [DONE]`` sentinel marks
    completion so a browser ``EventSource`` client can close cleanly.
    """

    def event_stream() -> Iterator[str]:
        for chunk in chain.stream({"question": req.question}):
            if chunk:
                yield f"data: {chunk}\n\n"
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
    state.chain = build_rag_chain(
        vectorstore, state.llm, use_reranker=state.reranker_loaded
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


@router.get("/health", response_model=HealthResponse)
def health(
    vectorstore: FAISS = Depends(get_vectorstore),
    llm: BaseChatModel = Depends(get_llm),
) -> HealthResponse:
    """Report liveness, indexed-document count and the active chat model."""
    return HealthResponse(
        status="ok",
        index_size=len(vectorstore.index_to_docstore_id),
        model=getattr(llm, "model", "unknown"),
    )
