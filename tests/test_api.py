"""Functional tests for the FastAPI RAG API.

All tests run offline: the chain, vectorstore and llm are swapped via
``app.dependency_overrides`` and the rebuild IO is monkeypatched, so no Mistral
call and no model download happen in CI. The lifespan handler is never entered
(the TestClient is used without its context manager), so startup does not try to
load the real index.
"""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import routes
from src.api.deps import get_chain, get_llm, get_vectorstore
from src.api.main import app


# ---------- Test fakes ----------

class _FakeChain:
    """Stand-in for the RAG chain: invoke returns a fixed answer, stream yields chunks."""

    def invoke(self, _input: dict) -> str:
        return "réponse ancrée"

    def stream(self, _input: dict) -> Iterator[str]:
        yield "réponse "
        yield "ancrée"


def _fake_vectorstore(size: int = 3) -> SimpleNamespace:
    """Minimal object exposing the only attribute /metadata reads."""
    return SimpleNamespace(index_to_docstore_id={str(i): i for i in range(size)})


def _fake_llm() -> SimpleNamespace:
    return SimpleNamespace(model="mistral-large-latest")


@pytest.fixture
def client() -> Iterator[TestClient]:
    """TestClient with the heavy dependencies overridden by fakes.

    Instantiated without ``with`` so the lifespan (real index/model load) never
    runs. Overrides are cleared after each test to avoid cross-test leakage.
    """
    app.dependency_overrides[get_chain] = lambda: _FakeChain()
    app.dependency_overrides[get_vectorstore] = lambda: _fake_vectorstore()
    app.dependency_overrides[get_llm] = _fake_llm
    # Default to "reranker not loaded" so /ask hits the injected fast chain
    # regardless of the use_reranker flag; tests that exercise the reranked path
    # opt in explicitly. Avoids state leaking between tests on the module-level app.
    app.state.reranker_loaded = False
    yield TestClient(app)
    app.dependency_overrides.clear()


# ---------- /metadata ----------

def test_metadata_ok(client: TestClient) -> None:
    """/metadata exposes the corpus identity card + active model config."""
    app.state.snapshot_date = "2026-05-29"
    app.state.reranker_loaded = True
    resp = client.get("/metadata")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["n_events"] > 0
    assert body["location"] == "Lyon"
    assert body["snapshot_date"] == "2026-05-29"
    assert body["embedding_model"] == "mistral-embed"
    assert body["llm_model"] == "mistral-large-latest"
    assert body["reranker_model"]  # non-empty
    assert body["reranker_loaded"] is True


# ---------- /ask ----------

def test_ask_valid_question(client: TestClient) -> None:
    resp = client.post("/ask", json={"question": "concerts jazz à Lyon ?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"]  # non-empty
    assert isinstance(body["elapsed_ms"], int)


def test_ask_uses_reranked_chain_when_requested_and_loaded(client: TestClient) -> None:
    """use_reranker=True + reranker_loaded → the reranked chain on app.state is used."""

    class _RerankedChain(_FakeChain):
        def invoke(self, _input: dict) -> str:
            return "réponse rerankée"

    app.state.reranker_loaded = True
    app.state.chain_reranked = _RerankedChain()
    resp = client.post("/ask", json={"question": "q", "use_reranker": True})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "réponse rerankée"


def test_ask_off_uses_fast_chain_even_when_reranker_loaded(client: TestClient) -> None:
    """use_reranker=False → the fast (injected) chain is used despite reranker_loaded."""

    class _RerankedChain(_FakeChain):
        def invoke(self, _input: dict) -> str:
            return "réponse rerankée"

    app.state.reranker_loaded = True
    app.state.chain_reranked = _RerankedChain()
    resp = client.post("/ask", json={"question": "q", "use_reranker": False})
    assert resp.status_code == 200
    # The injected fast chain answered, not the reranked one.
    assert resp.json()["answer"] == "réponse ancrée"


def test_ask_empty_question_is_422(client: TestClient) -> None:
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422


def test_ask_blank_question_is_422(client: TestClient) -> None:
    """Whitespace-only passes min_length but the strip validator rejects it."""
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 422


def test_ask_too_long_question_is_422(client: TestClient) -> None:
    resp = client.post("/ask", json={"question": "a" * 501})
    assert resp.status_code == 422


# ---------- /ask/stream ----------

def test_ask_stream_returns_sse(client: TestClient) -> None:
    resp = client.post("/ask/stream", json={"question": "danse fête de la musique ?"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert "data: " in resp.text
    assert "[DONE]" in resp.text


# ---------- /rebuild ----------

def test_rebuild_without_api_key_is_403(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("ADMIN_API_KEY", "secret")
    resp = client.post("/rebuild", json={"force": False})
    assert resp.status_code == 403


def test_rebuild_wrong_api_key_is_403(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("ADMIN_API_KEY", "secret")
    resp = client.post(
        "/rebuild", json={"force": False}, headers={"X-API-Key": "wrong"}
    )
    assert resp.status_code == 403


def test_rebuild_with_valid_api_key(client: TestClient, monkeypatch) -> None:
    """Good header → 200 + mode. Heavy IO/embedding calls are monkeypatched."""
    monkeypatch.setenv("ADMIN_API_KEY", "secret")

    # Stub state the handler reads (lifespan never ran).
    app.state.embeddings = object()
    app.state.llm = _fake_llm()
    app.state.reranker_loaded = False
    app.state.parquet_path = "unused.parquet"
    app.state.index_dir = "unused_dir"

    monkeypatch.setattr(routes.pd, "read_parquet", lambda _path: "df")
    monkeypatch.setattr(routes, "events_to_documents", lambda _df: ["doc1", "doc2"])
    monkeypatch.setattr(
        routes, "refresh_index", lambda _docs, _emb, _dir: (_fake_vectorstore(), 1, 2, 0)
    )
    monkeypatch.setattr(routes, "build_rag_chain", lambda _vs, _llm, use_reranker: _FakeChain())

    resp = client.post(
        "/rebuild", json={"force": False}, headers={"X-API-Key": "secret"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "incremental"
    assert body["n_added"] == 1
    assert body["n_updated"] == 2
    assert body["n_deleted"] == 0


def test_rebuild_force_does_full_rebuild(client: TestClient, monkeypatch) -> None:
    monkeypatch.setenv("ADMIN_API_KEY", "secret")
    app.state.embeddings = object()
    app.state.llm = _fake_llm()
    app.state.reranker_loaded = False
    app.state.parquet_path = "unused.parquet"
    app.state.index_dir = "unused_dir"

    monkeypatch.setattr(routes.pd, "read_parquet", lambda _path: "df")
    monkeypatch.setattr(routes, "events_to_documents", lambda _df: ["d1", "d2", "d3"])
    monkeypatch.setattr(routes, "build_index", lambda _docs, _emb, _dir: _fake_vectorstore())
    monkeypatch.setattr(routes, "build_rag_chain", lambda _vs, _llm, use_reranker: _FakeChain())

    resp = client.post(
        "/rebuild", json={"force": True}, headers={"X-API-Key": "secret"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "rebuild"
    assert body["n_added"] == 3


# ---------- Swagger ----------

def test_docs_available(client: TestClient) -> None:
    resp = client.get("/docs")
    assert resp.status_code == 200
