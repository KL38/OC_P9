"""FastAPI application: lifespan wiring, logging config and router mount.

Heavy resources (embeddings client, FAISS index, chat model, cross-encoder
reranker, and the assembled chain) are loaded once at startup and stored on
``app.state`` — never re-instantiated per request. If ``MISTRAL_API_KEY`` is
missing, ``get_embeddings``/``get_llm`` raise at startup and the app refuses to
boot, so the key-missing error never leaks into an HTTP response.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from src.api.routes import parquet_snapshot_date, router
from src.rag.chain import build_rag_chain, get_cross_encoder, get_llm
from src.rag.embeddings import get_embeddings
from src.rag.index import load_index

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("api")

ROOT = Path(__file__).resolve().parents[2]
INDEX_DIR = ROOT / "data" / "index" / "faiss"
PARQUET_PATH = ROOT / "data" / "processed" / "events.parquet"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load embeddings, index, llm, reranker and chain once at startup.

    The cross-encoder warm-up is wrapped in a try/except: if the model fails to
    load (e.g. no disk space for the ~2.3 GB download), the API still starts on
    the FAISS-only path instead of failing hard.
    """
    logger.info("Startup: loading embeddings, index, llm and chain...")
    app.state.embeddings = get_embeddings()
    app.state.vectorstore = load_index(INDEX_DIR, app.state.embeddings)
    app.state.llm = get_llm()
    app.state.parquet_path = PARQUET_PATH
    app.state.index_dir = INDEX_DIR
    app.state.snapshot_date = parquet_snapshot_date(PARQUET_PATH)

    try:
        get_cross_encoder()  # warm-up the reranker model into the process cache
        app.state.reranker_loaded = True
    except Exception as exc:  # noqa: BLE001 - degrade gracefully, never crash boot
        logger.error("Reranker unavailable, falling back to FAISS only: %s", exc)
        app.state.reranker_loaded = False

    # Two chains so the UI can toggle reranking per request, with no rebuild:
    #   - chain          : FAISS-only, fast (toggle off)
    #   - chain_reranked : cross-encoder reranking (toggle on)
    # If the reranker failed to load, both point to the FAISS-only chain so the
    # reranked path degrades gracefully instead of erroring.
    app.state.chain = build_rag_chain(
        app.state.vectorstore, app.state.llm, use_reranker=False
    )
    app.state.chain_reranked = (
        build_rag_chain(app.state.vectorstore, app.state.llm, use_reranker=True)
        if app.state.reranker_loaded
        else app.state.chain
    )
    logger.info(
        "Startup complete: %d docs indexed, reranker=%s",
        len(app.state.vectorstore.index_to_docstore_id),
        app.state.reranker_loaded,
    )
    yield
    logger.info("Shutdown.")


app = FastAPI(
    title="Puls-Events RAG API",
    description="POC RAG sur les événements culturels de Lyon (Open Agenda + Mistral + FAISS).",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
