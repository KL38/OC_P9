"""Unit tests for src/rag/chain.py and src/rag/prompts.py.

All tests run offline: a fake embedder (SHA-256 hash) backs the FAISS
vectorstore and a fake chat model captures the prompt without touching
the Mistral API. No MISTRAL_API_KEY required in CI.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

import pytest
from langchain_classic.retrievers.contextual_compression import (
    ContextualCompressionRetriever,
)
from langchain_community.cross_encoders import BaseCrossEncoder
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from src.rag.chain import (
    _future_only_filter,
    build_rag_chain,
    build_retriever,
    format_docs,
    get_llm,
)
from src.rag.prompts import (
    GROUNDED_SYSTEM_PROMPT,
    NO_RESULT_REPLY,
    build_prompt_template,
)


# ---------- Test fakes ----------

class _FakeEmbeddings(Embeddings):
    """Deterministic offline embedder (mirrors tests/test_index.py)."""

    DIM = 16

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255.0 for b in digest[: self.DIM]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _CapturingFakeLLM(BaseChatModel):
    """Chat model that captures the last prompt and returns a fixed reply.

    Used to assert the prompt the retriever + template feeds to the LLM, without
    hitting the Mistral API. ``captured_messages`` uses ``default_factory`` to
    avoid the mutable-default-list antipattern on Pydantic model fields.
    """

    reply: str = "fake-reply"
    captured_messages: list[BaseMessage] = Field(default_factory=list)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.captured_messages = messages
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.reply))]
        )

    @property
    def _llm_type(self) -> str:
        return "capturing-fake"


class _FakeCrossEncoder(BaseCrossEncoder, BaseModel):
    """Stub cross-encoder used by CrossEncoderReranker.

    Returns fixed scores in input order, padding with 0.0 if fewer scores
    than pairs are provided. Lets tests assert reranker integration without
    downloading the ~1.1 GB BAAI/bge-reranker-v2-m3 model.

    Multiple inheritance mirrors ``langchain_community.cross_encoders.FakeCrossEncoder``:
    ``BaseCrossEncoder`` (ABC) satisfies the reranker's typed field, ``BaseModel``
    provides a Pydantic-compatible init so ``_FakeCrossEncoder(scores=[...])`` works.
    """

    scores: list[float]

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        n = len(text_pairs)
        padded = list(self.scores) + [0.0] * max(0, n - len(self.scores))
        return padded[:n]


@pytest.fixture(autouse=True)
def _clear_cross_encoder_cache():
    """Ensure each test starts and ends with a clean cross-encoder cache.

    Without this, a stray real call to ``get_cross_encoder`` (from a future
    fixture, an import-time side effect, or a misplaced ``use_reranker=True``)
    would cache the 1.1 GB BAAI/bge-reranker-v2-m3 model for the rest of the
    pytest session and silently break tests that depend on the fake.
    """
    from src.rag.chain import get_cross_encoder

    get_cross_encoder.cache_clear()
    yield
    get_cross_encoder.cache_clear()


def _now_ts() -> float:
    return datetime.now(timezone.utc).timestamp()


def _make_event_doc(uid: str, text: str, *, days_offset: int = 1) -> Document:
    """Build a Document with the metadata shape produced by documents.py."""
    return Document(
        page_content=text,
        metadata={
            "uid": uid,
            "updatedat": "2026-01-01T00:00:00Z",
            "canonicalurl": f"https://openagenda.com/example/{uid}",
            "lastdate_end_ts": _now_ts() + days_offset * 86400,
        },
    )


@pytest.fixture
def vectorstore(tmp_path) -> FAISS:
    embeddings = _FakeEmbeddings()
    docs = [
        _make_event_doc("A", "concert de jazz à Lyon ce week-end", days_offset=2),
        _make_event_doc("B", "atelier archéologique au Centre Berthelot", days_offset=5),
        _make_event_doc("C", "exposition d'art moderne", days_offset=10),
    ]
    return FAISS.from_documents(
        docs, embeddings, ids=[d.metadata["uid"] for d in docs]
    )


# ---------- get_llm ----------

def test_get_llm_reads_temperature_from_env(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setenv("MISTRAL_TEMPERATURE", "0.42")
    llm = get_llm()
    assert llm.temperature == pytest.approx(0.42)


def test_get_llm_defaults_to_zero_temperature(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.delenv("MISTRAL_TEMPERATURE", raising=False)
    llm = get_llm()
    assert llm.temperature == pytest.approx(0.0)


def test_get_llm_explicit_temperature_overrides_env(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setenv("MISTRAL_TEMPERATURE", "0.99")
    llm = get_llm(temperature=0.2)
    assert llm.temperature == pytest.approx(0.2)


def test_get_llm_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    # Prevent dotenv from re-loading a real .env at the project root.
    monkeypatch.setattr("src.rag.chain.load_dotenv", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="MISTRAL_API_KEY is missing"):
        get_llm()


# ---------- format_docs ----------

def test_format_docs_separator_and_source_line():
    docs = [
        Document(page_content="alpha", metadata={"canonicalurl": "https://x/a"}),
        Document(page_content="beta", metadata={"canonicalurl": "https://x/b"}),
    ]
    formatted = format_docs(docs)
    assert "\n\n---\n\n" in formatted
    assert "[Source: https://x/a]" in formatted
    assert "[Source: https://x/b]" in formatted
    # Order is preserved
    assert formatted.index("alpha") < formatted.index("beta")


def test_format_docs_handles_missing_canonicalurl():
    docs = [Document(page_content="orphan", metadata={})]
    formatted = format_docs(docs)
    assert "[Source: n/a]" in formatted


def test_format_docs_handles_none_canonicalurl():
    """URL validator returns None for untrusted hosts — must render as n/a."""
    docs = [Document(page_content="rejected", metadata={"canonicalurl": None})]
    formatted = format_docs(docs)
    assert "[Source: n/a]" in formatted
    assert "[Source: None]" not in formatted


def test_format_docs_empty_list_returns_empty_string():
    assert format_docs([]) == ""


# ---------- prompts ----------

def test_build_prompt_template_exposes_expected_input_variables():
    template = build_prompt_template()
    assert set(template.input_variables) == {"today", "context", "question"}


def test_grounded_prompt_embeds_no_result_reply():
    template = build_prompt_template()
    rendered = template.format(today="2026-05-27", context="", question="?")
    assert NO_RESULT_REPLY in rendered


def test_grounded_prompt_contains_anti_hallucination_clauses():
    # Tied to phase A: prompt MUST forbid fabrication and prescribe fallback.
    assert "NE FABRIQUE JAMAIS" in GROUNDED_SYSTEM_PROMPT
    assert "EXCLUSIVEMENT" in GROUNDED_SYSTEM_PROMPT


# ---------- _future_only_filter ----------

def test_future_only_filter_keeps_future_events():
    future_ts = _now_ts() + 86400  # tomorrow
    assert _future_only_filter({"lastdate_end_ts": future_ts}) is True


def test_future_only_filter_drops_past_events():
    past_ts = _now_ts() - 86400  # yesterday
    assert _future_only_filter({"lastdate_end_ts": past_ts}) is False


def test_future_only_filter_drops_events_with_missing_timestamp():
    assert _future_only_filter({"lastdate_end_ts": None}) is False
    assert _future_only_filter({}) is False


# ---------- build_rag_chain ----------

def test_build_rag_chain_returns_runnable(vectorstore):
    chain = build_rag_chain(
        vectorstore, _CapturingFakeLLM(), future_only=False, use_reranker=False
    )
    assert isinstance(chain, Runnable)


def test_chain_invokes_retriever_and_llm_with_question(vectorstore):
    llm = _CapturingFakeLLM(reply="grounded answer")
    chain = build_rag_chain(vectorstore, llm, k=2, future_only=False, use_reranker=False)

    result = chain.invoke({"question": "concert de jazz"})

    assert result == "grounded answer"
    # The LLM saw a prompt that included the question and at least one
    # retrieved document's source URL.
    rendered = "\n".join(m.content for m in llm.captured_messages)
    assert "concert de jazz" in rendered
    assert "openagenda.com/example/" in rendered


def test_chain_today_variable_is_injected_at_invocation(vectorstore):
    llm = _CapturingFakeLLM()
    chain = build_rag_chain(vectorstore, llm, k=1, future_only=False, use_reranker=False)
    chain.invoke({"question": "test"})

    rendered = "\n".join(m.content for m in llm.captured_messages)
    expected_today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert expected_today in rendered


def test_chain_today_variable_injected_with_future_only_true(vectorstore):
    """Regression guard: the ``today`` projection must also work when the
    retriever applies the future-only filter."""
    llm = _CapturingFakeLLM()
    chain = build_rag_chain(vectorstore, llm, k=2, future_only=True, use_reranker=False)
    chain.invoke({"question": "test"})

    rendered = "\n".join(m.content for m in llm.captured_messages)
    expected_today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assert expected_today in rendered


def test_chain_with_future_only_excludes_past_events(tmp_path):
    embeddings = _FakeEmbeddings()
    docs = [
        _make_event_doc("PAST", "événement passé", days_offset=-10),
        _make_event_doc("FUTURE", "événement futur", days_offset=10),
    ]
    vs = FAISS.from_documents(
        docs, embeddings, ids=[d.metadata["uid"] for d in docs]
    )

    llm = _CapturingFakeLLM()
    chain = build_rag_chain(vs, llm, k=5, future_only=True, use_reranker=False)
    chain.invoke({"question": "événement"})

    rendered = "\n".join(m.content for m in llm.captured_messages)
    assert "openagenda.com/example/FUTURE" in rendered
    assert "openagenda.com/example/PAST" not in rendered


def test_chain_handles_empty_retrieval(tmp_path):
    """Filter that excludes every doc → chain still runs with empty context."""
    embeddings = _FakeEmbeddings()
    docs = [_make_event_doc("X", "anything", days_offset=-100)]  # all past
    vs = FAISS.from_documents(
        docs, embeddings, ids=[d.metadata["uid"] for d in docs]
    )

    llm = _CapturingFakeLLM(reply=NO_RESULT_REPLY)
    chain = build_rag_chain(vs, llm, k=5, future_only=True, use_reranker=False)

    result = chain.invoke({"question": "anything"})
    assert result == NO_RESULT_REPLY


# ---------- reranker (build_retriever) ----------

def test_build_retriever_without_reranker_returns_base_retriever(vectorstore):
    """When use_reranker=False, the helper returns the FAISS retriever directly
    (no compression wrapping). This is the "archive" path used by notebook 03."""
    retriever = build_retriever(vectorstore, use_reranker=False, future_only=False)
    assert not isinstance(retriever, ContextualCompressionRetriever)


def test_build_retriever_with_reranker_wraps_in_compression(vectorstore, monkeypatch):
    """When use_reranker=True, the helper wraps the FAISS retriever in a
    ContextualCompressionRetriever backed by a CrossEncoderReranker.

    The cross-encoder is mocked to avoid downloading the 1.1 GB
    BAAI/bge-reranker-v2-m3 model in CI.
    """
    monkeypatch.setattr(
        "src.rag.chain.get_cross_encoder",
        lambda model_name: _FakeCrossEncoder(scores=[0.9, 0.5, 0.1]),
    )
    retriever = build_retriever(
        vectorstore, use_reranker=True, k=2, fetch_k=10, future_only=False
    )
    assert isinstance(retriever, ContextualCompressionRetriever)


def test_build_retriever_with_reranker_keeps_top_k(vectorstore, monkeypatch):
    """The reranker reduces the FAISS candidate pool down to top-k by score.
    With k=1 and 3 indexed docs, exactly one doc reaches the chain."""
    monkeypatch.setattr(
        "src.rag.chain.get_cross_encoder",
        lambda model_name: _FakeCrossEncoder(scores=[0.9, 0.5, 0.1]),
    )
    retriever = build_retriever(
        vectorstore, use_reranker=True, k=1, fetch_k=10, future_only=False
    )
    docs = retriever.invoke("anything")
    assert len(docs) == 1


def test_build_rag_chain_with_reranker_invokes_chain_end_to_end(vectorstore, monkeypatch):
    """End-to-end exercise of build_rag_chain with use_reranker=True.

    Verifies that the ContextualCompressionRetriever wraps cleanly into the
    LCEL pipeline, that the cross-encoder is invoked through the compression
    layer, and that the LLM ultimately receives a prompt containing the
    reranked context. Catches wiring regressions that the per-component tests
    (build_retriever in isolation, build_rag_chain with use_reranker=False)
    would miss.
    """
    monkeypatch.setattr(
        "src.rag.chain.get_cross_encoder",
        lambda model_name: _FakeCrossEncoder(scores=[0.9, 0.5, 0.1]),
    )
    llm = _CapturingFakeLLM(reply="reranked answer")
    chain = build_rag_chain(
        vectorstore, llm, k=2, fetch_k=10, future_only=False, use_reranker=True
    )

    result = chain.invoke({"question": "concert de jazz"})

    assert result == "reranked answer"
    # The LLM saw a prompt containing the reranked context (at least one source URL)
    rendered = "\n".join(m.content for m in llm.captured_messages)
    assert "concert de jazz" in rendered
    assert "openagenda.com/example/" in rendered
