"""FAISS index module — build, load and incrementally refresh the vector store.

Each document's metadata["uid"] is used as the FAISS id (via the ids= argument)
so that downstream operations (delete, add_documents) can address documents by
their Open Agenda uid rather than internal FAISS integers.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


def _parse_updatedat(value: str | None) -> datetime:
    """Parse an ISO 8601 timestamp from Open Agenda into a tz-aware UTC datetime.

    Normalising to UTC avoids false-positive updates when the source string
    representation varies (e.g. "Z" suffix vs "+00:00" offset, or different
    fractional-second precision) while the actual instant is unchanged.
    Raises ValueError if the value is missing or unparseable.
    """
    if not value:
        raise ValueError("updatedat is missing or empty")
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def _build_incoming_index(documents: list[Document]) -> dict[str, Document]:
    """Build a {uid: Document} dict, logging a warning on duplicate uids."""
    incoming: dict[str, Document] = {}
    for doc in documents:
        uid = doc.metadata.get("uid")
        if not uid:
            raise ValueError("Document is missing required metadata['uid']")
        if uid in incoming:
            logger.warning(
                "Duplicate uid in input documents: %s — last occurrence wins", uid
            )
        incoming[uid] = doc
    return incoming


def build_index(
    documents: list[Document],
    embeddings: Embeddings,
    persist_dir: Path,
) -> FAISS:
    """Build a fresh FAISS index from documents and persist it to disk.

    Each document's metadata["uid"] is used as the FAISS id. Validates that
    every document has a uid and warns on duplicates. Raises ValueError if
    the document list is empty.
    """
    if not documents:
        raise ValueError("Cannot build an index from an empty document list.")
    incoming = _build_incoming_index(documents)  # validates uid + dedup warning
    deduped = list(incoming.values())
    ids = list(incoming.keys())
    vectorstore = FAISS.from_documents(deduped, embeddings, ids=ids)
    persist_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(persist_dir))
    logger.info("Built fresh index with %d documents at %s", len(deduped), persist_dir)
    return vectorstore


def load_index(persist_dir: Path, embeddings: Embeddings) -> FAISS:
    """Load a previously persisted FAISS index from disk.

    Uses allow_dangerous_deserialization=True: this is safe here because the
    .pkl file is produced by our own scripts/build_index.py, never from an
    untrusted source.

    Raises:
        FileNotFoundError: if index.faiss or index.pkl is missing in persist_dir.
        Exception: any deserialization error propagated from LangChain/pickle
            (e.g. truncated or incompatible-version index file).
    """
    return FAISS.load_local(
        str(persist_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def refresh_index(
    documents: list[Document],
    embeddings: Embeddings,
    persist_dir: Path,
) -> tuple[FAISS, int, int, int]:
    """Update an existing FAISS index incrementally.

    Compares incoming documents (by uid) with those already indexed:
    - new uids are added,
    - uids whose updatedat is more recent (after datetime normalisation) are
      deleted then re-added,
    - uids no longer present in the input set are deleted.

    If the existing index cannot be loaded (missing or corrupted files), this
    function falls back to a full rebuild and logs a warning.

    Returns (vectorstore, n_added, n_updated, n_deleted).
    """
    if not documents:
        raise ValueError("Cannot refresh an index from an empty document list.")

    try:
        vectorstore = load_index(persist_dir, embeddings)
    except Exception as exc:
        logger.warning(
            "Existing index at %s could not be loaded (%s). Falling back to full rebuild.",
            persist_dir,
            exc,
        )
        vectorstore = build_index(documents, embeddings, persist_dir)
        return vectorstore, len(documents), 0, 0

    # Build the indexed snapshot {uid: updatedat as UTC datetime}.
    # If an indexed doc has a missing/invalid updatedat, we force its replacement
    # by treating it as infinitely old.
    epoch_min = datetime.min.replace(tzinfo=timezone.utc)
    indexed: dict[str, datetime] = {}
    for doc_id in vectorstore.index_to_docstore_id.values():
        doc = vectorstore.docstore.search(doc_id)
        try:
            indexed[doc_id] = _parse_updatedat(doc.metadata.get("updatedat"))
        except ValueError as exc:
            logger.warning(
                "Indexed doc %s has invalid updatedat (%s) — will be re-embedded",
                doc_id,
                exc,
            )
            indexed[doc_id] = epoch_min

    incoming = _build_incoming_index(documents)

    # Validate every incoming updatedat upfront so we fail fast with a clear message.
    incoming_dts: dict[str, datetime] = {}
    for uid, doc in incoming.items():
        try:
            incoming_dts[uid] = _parse_updatedat(doc.metadata.get("updatedat"))
        except ValueError as exc:
            raise ValueError(
                f"Incoming document {uid!r} has invalid updatedat: {exc}"
            ) from exc

    new_uids = incoming.keys() - indexed.keys()
    deleted_uids = indexed.keys() - incoming.keys()
    updated_uids = {
        uid for uid in indexed.keys() & incoming.keys()
        if incoming_dts[uid] > indexed[uid]
    }

    to_delete = list(deleted_uids | updated_uids)
    if to_delete:
        vectorstore.delete(ids=to_delete)

    to_add_uids = list(new_uids | updated_uids)
    if to_add_uids:
        vectorstore.add_documents(
            [incoming[uid] for uid in to_add_uids],
            ids=to_add_uids,
        )

    if to_delete or to_add_uids:
        vectorstore.save_local(str(persist_dir))

    n_added = len(new_uids)
    n_updated = len(updated_uids)
    n_deleted = len(deleted_uids)
    logger.info(
        "Refresh: %d new | %d updated | %d deleted (final size: %d)",
        n_added,
        n_updated,
        n_deleted,
        len(vectorstore.index_to_docstore_id),
    )
    return vectorstore, n_added, n_updated, n_deleted
