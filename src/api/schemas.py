"""Pydantic request/response models for the RAG API.

Validation lives at the HTTP boundary (the user-input sanitization TODO from
the Phase C review): an out-of-bounds question is rejected with 422 before it
ever reaches the chain.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    """Body of ``POST /ask`` and ``POST /ask/stream``."""

    question: str = Field(min_length=1, max_length=500)
    # Per-request reranker toggle, driven by the Streamlit sidebar switch.
    # Defaults to True (best relevance); the UI flips it off for faster CPU
    # responses. Ignored when the cross-encoder failed to load at startup — the
    # API then falls back to the FAISS-only chain (see routes._select_chain).
    use_reranker: bool = True


# On verifie que la question n'est pas vide.
    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        """Trim surrounding whitespace; a blank-only question fails min_length."""
        stripped = v.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


class AskResponse(BaseModel):
    """Answer returned by ``POST /ask``.

    Sources are not exposed in this POC (decided 2026-05-29); the grounded
    answer already cites its source URL inline. A structured ``sources`` field
    is tracked as a future improvement.
    """

    answer: str
    elapsed_ms: int


class RebuildRequest(BaseModel):
    """Body of ``POST /rebuild``.

    ``force=True`` triggers a full rebuild; otherwise an incremental refresh is
    attempted (falling back to a full rebuild if no index exists yet).
    """

    force: bool = False


class RebuildResponse(BaseModel):
    """Outcome of a ``POST /rebuild`` operation."""

    mode: str  # "incremental" | "rebuild"
    n_added: int
    n_updated: int
    n_deleted: int
    elapsed_s: float


class MetadataResponse(BaseModel):
    """Corpus identity card + active model config, returned by ``GET /metadata``.

    Doubles as a healthcheck target: ``status`` stays ``"ok"`` so a Docker
    ``HEALTHCHECK`` can hit this single endpoint.
    """

    status: str
    n_events: int
    location: str
    snapshot_date: str
    embedding_model: str
    llm_model: str
    reranker_model: str
    reranker_loaded: bool
