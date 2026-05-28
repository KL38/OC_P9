"""Unit tests for src/rag/index.py.

Uses a deterministic fake embedder so tests never hit the Mistral API
(fast, free, deterministic).
"""

from __future__ import annotations

import hashlib

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.rag.index import build_index, load_index, refresh_index


class _FakeEmbeddings(Embeddings):
    """Deterministic fake embedder for tests.

    Each text is hashed into a fixed-dimension vector via SHA-256.
    Two identical texts always produce the same vector; different texts produce
    different (but reproducible) vectors. No network, no API key needed.
    """

    DIM = 16

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255.0 for b in digest[: self.DIM]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _make_doc(uid: str, text: str, updatedat: str = "2026-01-01T00:00:00Z", **extra) -> Document:
    metadata = {"uid": uid, "updatedat": updatedat, **extra}
    return Document(page_content=text, metadata=metadata)


# ---------- build_index + load_index round-trip ----------

def test_build_and_load_index_round_trip(tmp_path):
    embeddings = _FakeEmbeddings()
    docs = [
        _make_doc("A", "concert de jazz"),
        _make_doc("B", "atelier pour enfants"),
        _make_doc("C", "exposition d'art"),
    ]
    persist_dir = tmp_path / "faiss"

    build_index(docs, embeddings, persist_dir)
    assert (persist_dir / "index.faiss").exists()
    assert (persist_dir / "index.pkl").exists()

    reloaded = load_index(persist_dir, embeddings)
    assert len(reloaded.index_to_docstore_id) == 3


def test_similarity_search_returns_document(tmp_path):
    embeddings = _FakeEmbeddings()
    docs = [_make_doc("A", "concert de jazz à Lyon")]
    persist_dir = tmp_path / "faiss"

    build_index(docs, embeddings, persist_dir)
    reloaded = load_index(persist_dir, embeddings)

    results = reloaded.similarity_search("concert", k=1)
    assert len(results) == 1
    assert isinstance(results[0], Document)
    assert results[0].metadata["uid"] == "A"


# ---------- filter=callable ----------

def test_filter_callable_filters_by_metadata(tmp_path):
    embeddings = _FakeEmbeddings()
    docs = [
        _make_doc("A", "event passé", category="past"),
        _make_doc("B", "event futur", category="future"),
        _make_doc("C", "autre event futur", category="future"),
    ]
    persist_dir = tmp_path / "faiss"

    build_index(docs, embeddings, persist_dir)
    vs = load_index(persist_dir, embeddings)

    results = vs.similarity_search(
        "event",
        k=3,
        fetch_k=10,
        filter=lambda m: m.get("category") == "future",
    )
    uids = {r.metadata["uid"] for r in results}
    assert uids == {"B", "C"}


# ---------- refresh_index ----------

def test_refresh_index_adds_new_documents(tmp_path):
    embeddings = _FakeEmbeddings()
    persist_dir = tmp_path / "faiss"

    initial = [
        _make_doc("A", "doc A", updatedat="2026-01-01T00:00:00Z"),
        _make_doc("B", "doc B", updatedat="2026-01-01T00:00:00Z"),
        _make_doc("C", "doc C", updatedat="2026-01-01T00:00:00Z"),
    ]
    build_index(initial, embeddings, persist_dir)

    updated = initial + [_make_doc("D", "doc D", updatedat="2026-01-02T00:00:00Z")]
    vs, n_added, n_updated, n_deleted = refresh_index(updated, embeddings, persist_dir)

    assert n_added == 1
    assert n_updated == 0
    assert n_deleted == 0
    assert len(vs.index_to_docstore_id) == 4


def test_refresh_index_updates_modified_documents(tmp_path):
    embeddings = _FakeEmbeddings()
    persist_dir = tmp_path / "faiss"

    initial = [
        _make_doc("A", "doc A original", updatedat="2026-01-01T00:00:00Z"),
        _make_doc("B", "doc B", updatedat="2026-01-01T00:00:00Z"),
    ]
    build_index(initial, embeddings, persist_dir)

    # B has a newer updatedat → must be re-embedded
    revised = [
        _make_doc("A", "doc A original", updatedat="2026-01-01T00:00:00Z"),
        _make_doc("B", "doc B revised content", updatedat="2026-02-01T00:00:00Z"),
    ]
    vs, n_added, n_updated, n_deleted = refresh_index(revised, embeddings, persist_dir)

    assert n_added == 0
    assert n_updated == 1
    assert n_deleted == 0
    # Verify B's content was replaced
    b_doc = vs.docstore.search("B")
    assert b_doc.page_content == "doc B revised content"


def test_refresh_index_deletes_missing_documents(tmp_path):
    embeddings = _FakeEmbeddings()
    persist_dir = tmp_path / "faiss"

    initial = [
        _make_doc("A", "doc A"),
        _make_doc("B", "doc B"),
        _make_doc("C", "doc C"),
    ]
    build_index(initial, embeddings, persist_dir)

    # B and C are gone, only A remains
    survivors = [_make_doc("A", "doc A")]
    vs, n_added, n_updated, n_deleted = refresh_index(survivors, embeddings, persist_dir)

    assert n_added == 0
    assert n_updated == 0
    assert n_deleted == 2
    assert len(vs.index_to_docstore_id) == 1


def test_refresh_index_is_idempotent(tmp_path):
    embeddings = _FakeEmbeddings()
    persist_dir = tmp_path / "faiss"

    docs = [
        _make_doc("A", "doc A", updatedat="2026-01-01T00:00:00Z"),
        _make_doc("B", "doc B", updatedat="2026-01-01T00:00:00Z"),
    ]
    build_index(docs, embeddings, persist_dir)

    # Refresh with the exact same set → no change
    vs, n_added, n_updated, n_deleted = refresh_index(docs, embeddings, persist_dir)

    assert n_added == 0
    assert n_updated == 0
    assert n_deleted == 0
    assert len(vs.index_to_docstore_id) == 2


# ---------- Robustness improvements (Tier 1 + Tier 2 corrections) ----------

def test_refresh_idempotent_across_iso8601_format_variations(tmp_path):
    """The same instant expressed differently must NOT trigger an update."""
    embeddings = _FakeEmbeddings()
    persist_dir = tmp_path / "faiss"

    # Build with "Z" suffix
    initial = [_make_doc("A", "doc A", updatedat="2026-01-01T12:00:00Z")]
    build_index(initial, embeddings, persist_dir)

    # Refresh with "+00:00" offset — same instant
    same_instant_different_format = [
        _make_doc("A", "doc A", updatedat="2026-01-01T12:00:00+00:00")
    ]
    _vs, n_added, n_updated, n_deleted = refresh_index(
        same_instant_different_format, embeddings, persist_dir
    )

    assert (n_added, n_updated, n_deleted) == (0, 0, 0)


def test_build_index_rejects_empty_documents():
    with pytest.raises(ValueError, match="empty document list"):
        build_index([], _FakeEmbeddings(), persist_dir=None)  # type: ignore[arg-type]


def test_build_index_warns_on_duplicate_uid(tmp_path, caplog):
    embeddings = _FakeEmbeddings()
    persist_dir = tmp_path / "faiss"

    docs = [
        _make_doc("A", "first version"),
        _make_doc("A", "second version"),  # duplicate uid
    ]
    with caplog.at_level("WARNING"):
        vs = build_index(docs, embeddings, persist_dir)

    assert any("Duplicate uid" in r.message for r in caplog.records)
    # Only one entry kept — the last one (LangChain ids must be unique)
    assert len(vs.index_to_docstore_id) == 1
    assert vs.docstore.search("A").page_content == "second version"


def test_refresh_falls_back_to_rebuild_when_index_missing(tmp_path):
    """If the persist dir is empty/missing, refresh should rebuild from scratch."""
    embeddings = _FakeEmbeddings()
    persist_dir = tmp_path / "faiss_does_not_exist"

    docs = [
        _make_doc("A", "doc A"),
        _make_doc("B", "doc B"),
    ]
    vs, n_added, n_updated, n_deleted = refresh_index(docs, embeddings, persist_dir)

    # All docs reported as "added" (fallback to fresh build)
    assert n_added == 2
    assert n_updated == 0
    assert n_deleted == 0
    assert len(vs.index_to_docstore_id) == 2


def test_refresh_raises_on_invalid_incoming_updatedat(tmp_path):
    embeddings = _FakeEmbeddings()
    persist_dir = tmp_path / "faiss"

    build_index([_make_doc("A", "doc A")], embeddings, persist_dir)

    bad = [_make_doc("A", "doc A", updatedat="not-a-date")]
    with pytest.raises(ValueError, match="invalid updatedat"):
        refresh_index(bad, embeddings, persist_dir)
