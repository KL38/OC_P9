"""Build the OpenAgenda events dataset.

Run from the project root:

    uv run python scripts/build_dataset.py

Outputs:
- ``data/raw/openagenda_lyon_YYYY-MM-DD.json``  (raw consolidated payload)
- ``data/processed/events.parquet``             (flattened + cleaned dataset)
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Make ``src`` importable when running this file directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.fetch import fetch_all, save_raw  # noqa: E402
from src.data.preprocess import preprocess  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("build_dataset")

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def build_default_where(city: str = "Lyon", days_back: int = 365) -> str:
    """Return an ODS ``where`` filter for a rolling window ending today."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days_back)).date().isoformat()
    return f'firstdate_begin > "{cutoff}" and location_city = "{city}"'


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the OpenAgenda events dataset.")
    parser.add_argument(
        "--where",
        default=None,
        help="ODS 'where' filter (default: rolling 1-year window on Lyon)",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional cap on the number of records fetched (for quick tests)",
    )
    parser.add_argument(
        "--skip-raw",
        action="store_true",
        help="Do not write the raw JSON dump (still writes the parquet)",
    )
    args = parser.parse_args()

    where = args.where or build_default_where()
    logger.info("Filter: %s", where)

    records = fetch_all(where=where, max_records=args.max_records)
    logger.info("Fetched %d records total", len(records))

    if not args.skip_raw:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        raw_path = RAW_DIR / f"openagenda_lyon_{stamp}.json"
        save_raw(records, raw_path)

    df = preprocess(records)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "events.parquet"
    df.to_parquet(out_path, index=False)
    logger.info("Wrote %d events to %s", len(df), out_path)


if __name__ == "__main__":
    main()
