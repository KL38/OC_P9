"""Streamlit demo UI for the Puls-Events RAG API.

A product-style chat front-end for the live demo. It calls the API over HTTP
(``/ask/stream`` with a fallback to ``/ask``) and keeps a *local display
history only* — the RAG backend is stateless (no conversational memory, out of
scope for the POC, cf. brief step 4).

Run locally:   uv run streamlit run src/ui/app.py
In compose:    the ``ui`` service sets API_BASE_URL=http://api:8000
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Streamlit puts the script's own folder on sys.path, not the project root, so
# absolute ``src.ui`` imports would fail. Add the repo root explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx  # noqa: E402  (must follow the sys.path bootstrap above)
import streamlit as st  # noqa: E402

from src.ui.api_client import api_base_url, ask, ask_stream, get_metadata  # noqa: E402

# A few in-corpus questions from the golden set, surfaced as clickable examples.
EXAMPLE_QUESTIONS = [
    "Je cherche un spectacle de danse pour le soir du 21 juin à Lyon, une recommandation ?",
    "Que faire pour la Fête de la Musique à Lyon le 21 juin 2026 ?",
    "Y a-t-il des ateliers scientifiques sur la météo ou le climat à Lyon prochainement ?",
]


def _message_caption(message: dict) -> str:
    """Latency caption, in seconds with one decimal (e.g. '⏱️ 1.2 s')."""
    elapsed_ms = message.get("elapsed_ms")
    if elapsed_ms is None:
        return ""
    return f"⏱️ {elapsed_ms / 1000:.1f} s"


def _render_sidebar() -> None:
    """Show the corpus identity card from ``/metadata`` + a clear button."""
    with st.sidebar:
        st.subheader("ℹ️ Corpus")
        try:
            meta = get_metadata()
        except httpx.HTTPError as exc:
            st.warning(f"API injoignable sur {api_base_url()}.\n\n{exc}")
        else:
            st.metric("Événements indexés", meta["n_events"])
            st.caption(
                f"📍 {meta['location']} · snapshot {meta['snapshot_date']}\n\n"
                f"🧠 LLM : {meta['llm_model']}\n\n"
                f"🔎 embeddings : {meta['embedding_model']}"
            )
            # Per-request reranker toggle. Initialised once from the corpus's
            # availability, then owned by session_state (passing both `value` and
            # `key` would trigger a Streamlit warning on rerun). Disabled when the
            # cross-encoder did not load on the API side.
            reranker_available = meta.get("reranker_loaded", False)
            if "use_reranker" not in st.session_state:
                st.session_state.use_reranker = reranker_available
            st.toggle(
                "♻️ Reranker",
                key="use_reranker",
                disabled=not reranker_available,
                help=(
                    "Réordonne les candidats avec un cross-encoder pour gagner "
                    "en pertinence. Plus lent sur CPU — désactive-le pour des "
                    "réponses plus rapides."
                ),
            )
            if not reranker_available:
                st.caption("⚠️ Reranker indisponible (modèle non chargé).")

        st.divider()
        if st.button(
            "🗑️ Effacer la conversation",
            use_container_width=True,
            disabled=not st.session_state.get("messages"),
        ):
            st.session_state.messages = []
            st.rerun()


def _answer_question(question: str) -> None:
    """Append the user turn, stream the assistant answer, store both turns."""
    use_reranker = st.session_state.get("use_reranker", True)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        start = time.perf_counter()
        try:
            answer = st.write_stream(ask_stream(question, use_reranker=use_reranker))
        except httpx.HTTPError:
            # Fallback to the single-block endpoint if streaming is unavailable.
            with st.spinner("Recherche en cours..."):
                answer = ask(question, use_reranker=use_reranker)["answer"]
            st.markdown(answer)
        assistant_msg = {
            "role": "assistant",
            "content": answer,
            "elapsed_ms": int((time.perf_counter() - start) * 1000),
        }
        st.caption(_message_caption(assistant_msg))

    st.session_state.messages.append(assistant_msg)


def main() -> None:
    st.set_page_config(page_title="Puls-Events — Assistant culturel", page_icon="🎭")
    st.title("🎭 Puls-Events")
    st.caption("Assistant culturel — événements à Lyon. Posez votre question.")

    _render_sidebar()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Replay the local display history.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if caption := _message_caption(message):
                st.caption(caption)

    # Clickable example questions — only before the first turn, to stay clean.
    if not st.session_state.messages:
        st.write("**Exemples :**")
        for example in EXAMPLE_QUESTIONS:
            if st.button(example, use_container_width=True):
                _answer_question(example)
                st.rerun()

    if prompt := st.chat_input("Votre question sur les événements à Lyon..."):
        _answer_question(prompt)
        st.rerun()


if __name__ == "__main__":
    main()
