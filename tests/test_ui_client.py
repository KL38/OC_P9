"""Unit tests for the UI's HTTP client — focused on the SSE parser.

No real HTTP happens: ``httpx.stream`` is monkeypatched with a fake that yields
canned text chunks, so we can assert that events split across chunks, multi-line
payloads, and the ``[DONE]`` sentinel are all handled correctly.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from src.ui import api_client


class _FakeResponse:
    """Minimal stand-in for an httpx streaming response."""

    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks

    def raise_for_status(self) -> None:  # noqa: D401 - no-op for the happy path
        return None

    def iter_text(self) -> Iterator[str]:
        yield from self._chunks


class _FakeStreamCM:
    """Context manager returned by the patched ``httpx.stream``."""

    def __init__(self, chunks: list[str]) -> None:
        self._resp = _FakeResponse(chunks)

    def __enter__(self) -> _FakeResponse:
        return self._resp

    def __exit__(self, *_exc: object) -> bool:
        return False


def _patch_stream(monkeypatch: pytest.MonkeyPatch, chunks: list[str]) -> None:
    monkeypatch.setattr(
        api_client.httpx, "stream", lambda *_a, **_k: _FakeStreamCM(chunks)
    )


def test_ask_stream_reassembles_events_split_across_chunks(monkeypatch) -> None:
    """An event boundary can land mid-chunk; tokens must be reassembled."""
    chunks = ['data: "Bon', 'jour"\n\n', 'data: "à toi"\n\ndata: [DON', "E]\n\n"]
    _patch_stream(monkeypatch, chunks)
    assert list(api_client.ask_stream("q")) == ["Bonjour", "à toi"]


def test_ask_stream_preserves_newline_inside_payload(monkeypatch) -> None:
    """A newline-only / newline-bearing chunk survives via JSON encoding."""
    chunks = [f"data: {json.dumps('a\nb')}\n\n", "data: [DONE]\n\n"]
    _patch_stream(monkeypatch, chunks)
    assert list(api_client.ask_stream("q")) == ["a\nb"]


def test_ask_stream_stops_at_done_sentinel(monkeypatch) -> None:
    """Anything after [DONE] is never yielded."""
    chunks = [f'data: {json.dumps("x")}\n\ndata: [DONE]\n\ndata: {json.dumps("leaked")}\n\n']
    _patch_stream(monkeypatch, chunks)
    assert list(api_client.ask_stream("q")) == ["x"]
