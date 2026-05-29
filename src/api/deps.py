"""FastAPI dependency providers.

Routes depend on these instead of reading ``app.state`` directly, so tests can
swap the chain / vectorstore / llm via ``app.dependency_overrides`` without any
Mistral call or model download.
"""

from __future__ import annotations

import os

from fastapi import Header, HTTPException, Request
from langchain_community.vectorstores import FAISS
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable


def get_chain(request: Request) -> Runnable:
    """Return the RAG chain initialised once at startup."""
    return request.app.state.chain


def get_vectorstore(request: Request) -> FAISS:
    """Return the FAISS vectorstore initialised once at startup."""
    return request.app.state.vectorstore


def get_llm(request: Request) -> BaseChatModel:
    """Return the chat model initialised once at startup."""
    return request.app.state.llm


def require_admin(x_api_key: str | None = Header(default=None)) -> None:
    """Reject the request unless ``X-API-Key`` matches ``ADMIN_API_KEY``.

    A missing header or an unset/empty ``ADMIN_API_KEY`` both yield 403 (rather
    than 422) so the endpoint stays closed by default.
    """
    expected = os.environ.get("ADMIN_API_KEY")
    if not expected or x_api_key != expected:
        raise HTTPException(status_code=403, detail="Forbidden")
