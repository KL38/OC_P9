"""HTTP client for the Puls-Events RAG API.

The Streamlit UI talks to the API over HTTP only — it never imports the RAG
chain — so the two run as independent processes / containers. The API base URL
comes from ``API_BASE_URL`` (default ``http://localhost:8000``), which lets the
same code target ``localhost`` in dev and the ``api`` service in docker-compose.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import httpx

DEFAULT_BASE_URL = "http://localhost:8000"

# Generous timeout: a cold first call also warms the reranker on the API side.
_REQUEST_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
_METADATA_TIMEOUT = 10.0

_SSE_DATA_PREFIX = "data: "
_SSE_DONE = "[DONE]"


def api_base_url() -> str:
    """Return the API base URL from the environment, without a trailing slash."""
    return os.environ.get("API_BASE_URL", DEFAULT_BASE_URL).rstrip("/")


def get_metadata(base_url: str | None = None) -> dict:
    """Fetch the corpus identity card from ``GET /metadata``."""
    base = base_url or api_base_url()
    resp = httpx.get(f"{base}/metadata", timeout=_METADATA_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def ask(question: str, use_reranker: bool = True, base_url: str | None = None) -> dict:
    """Call ``POST /ask`` and return the full ``{answer, elapsed_ms}`` payload."""
    base = base_url or api_base_url()
    resp = httpx.post(
        f"{base}/ask",
        json={"question": question, "use_reranker": use_reranker},
        timeout=_REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def ask_stream(
    question: str, use_reranker: bool = True, base_url: str | None = None
) -> Iterator[str]:
    """Yield answer chunks from ``POST /ask/stream`` (Server-Sent Events).

    Events are separated by a blank line; each carries a JSON-encoded ``data: ``
    payload (the server encodes chunks as JSON so embedded newlines survive),
    and the terminal ``data: [DONE]`` sentinel ends the stream.
    """
    base = base_url or api_base_url()
    buffer = ""
    with httpx.stream(
        "POST",
        f"{base}/ask/stream",
        json={"question": question, "use_reranker": use_reranker},
        timeout=_REQUEST_TIMEOUT,
    ) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_text():
            buffer += chunk
            while "\n\n" in buffer:
                event, buffer = buffer.split("\n\n", 1)
                if not event.startswith(_SSE_DATA_PREFIX):
                    continue
                payload = event[len(_SSE_DATA_PREFIX) :]
                if payload == _SSE_DONE:
                    return
                yield json.loads(payload)
