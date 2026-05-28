"""Build (or incrementally refresh) the FAISS index from the events parquet.

Run from the project root:

    uv run python scripts/build_index.py                  # full rebuild
    uv run python scripts/build_index.py --incremental    # incremental refresh

Outputs:
- ``data/index/faiss/index.faiss``   (FAISS binary index)
- ``data/index/faiss/index.pkl``     (LangChain docstore: documents + metadata)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

# Make ``src`` importable when running this file directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rag.documents import events_to_documents  # noqa: E402
from src.rag.embeddings import DEFAULT_MODEL, get_embeddings  # noqa: E402
from src.rag.index import build_index, refresh_index  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("build_index")

DEFAULT_PARQUET = ROOT / "data" / "processed" / "events.parquet"
DEFAULT_OUTPUT = ROOT / "data" / "index" / "faiss"


def _index_exists(persist_dir: Path) -> bool:
    """Return True if a previously persisted FAISS index can be found."""
    return (persist_dir / "index.faiss").exists() and (persist_dir / "index.pkl").exists()


def _positive_int(value: str) -> int:
    """argparse type validator: reject zero and negative integers."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer (got {value!r})")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or refresh the FAISS index.")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=DEFAULT_PARQUET,
        help=f"Path to the events parquet (default: {DEFAULT_PARQUET.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Persist directory for the index (default: {DEFAULT_OUTPUT.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Mistral embeddings model id (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Optional cap on the number of events indexed (for quick tests). Must be > 0.",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help=(
            "If set and an index already exists at --output, refresh it incrementally "
            "(new / updated / deleted events) instead of rebuilding from scratch."
        ),
    )
    args = parser.parse_args()

    logger.info("Reading parquet: %s", args.parquet)
    df = pd.read_parquet(args.parquet)
    if args.limit is not None:
        df = df.head(args.limit)
        logger.info("Limited dataset to first %d rows", args.limit)
    logger.info("Loaded %d events", len(df))

    documents = events_to_documents(df)
    embeddings = get_embeddings(args.model)

    start = time.perf_counter()
    use_refresh = args.incremental and _index_exists(args.output)
    if args.incremental and not use_refresh:
        logger.warning(
            "--incremental requested but no existing index found at %s — falling back to full rebuild",
            args.output,
        )

    if use_refresh:
        logger.info("Mode: incremental refresh")
        _vs, n_added, n_updated, n_deleted = refresh_index(documents, embeddings, args.output)
        logger.info(
            "Refresh complete: %d new | %d updated | %d deleted",
            n_added,
            n_updated,
            n_deleted,
        )
    else:
        logger.info("Mode: full rebuild")
        build_index(documents, embeddings, args.output)
        logger.info("Indexed %d events", len(documents))

    elapsed = time.perf_counter() - start
    logger.info("Total duration: %.1f s", elapsed)
    logger.info("Index persisted at: %s", args.output.resolve())


if __name__ == "__main__":
    main()
