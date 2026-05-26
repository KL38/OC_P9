"""OpenAgenda data fetching from the Opendatasoft Explore API v2.1.

The public Opendatasoft Records API caps each call at 100 records (`limit`)
and total offset at 10_000 without a `group_by`. We paginate inside these
bounds. For larger volumes the `/exports` endpoint would be preferable.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

API_BASE = "https://public.opendatasoft.com/api/explore/v2.1"
DATASET = "evenements-publics-openagenda"

# Default filter: rolling 1-year window (configured at run-time in the script)
# Kept here only as a fallback constant.
DEFAULT_WHERE = 'firstdate_begin > "2025-05-26" and location_city = "Lyon"'

PAGE_SIZE = 100      # Opendatasoft v2.1 hard cap per call
MAX_OFFSET = 10_000  # Opendatasoft v2.1 hard cap without group_by


def fetch_page(
    offset: int = 0,
    limit: int = PAGE_SIZE,
    where: str = DEFAULT_WHERE,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Fetch a single page from the Opendatasoft Records API.

    Returns the parsed JSON response, which includes ``total_count`` and
    ``results`` (a list of record dicts).
    """
    url = f"{API_BASE}/catalog/datasets/{DATASET}/records"
    params = {"where": where, "limit": limit, "offset": offset}
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def fetch_all(
    where: str = DEFAULT_WHERE,
    max_records: int | None = None,
    sleep_between: float = 0.2,
) -> list[dict[str, Any]]:
    """Fetch every record matching ``where`` by paginating the Records API.

    Stops when:
    - the total number of records announced by the API has been collected,
    - ``max_records`` is reached,
    - the API max offset (10_000) is reached,
    - or the API returns an empty page.
    """
    records: list[dict[str, Any]] = []
    offset = 0
    total_count: int | None = None

    while True:
        if offset >= MAX_OFFSET:
            logger.warning("Reached API max offset (%d), stopping", MAX_OFFSET)
            break

        page = fetch_page(offset=offset, limit=PAGE_SIZE, where=where)

        if total_count is None:
            total_count = int(page.get("total_count", 0))
            logger.info("Total records matching filter: %d", total_count)

        results = page.get("results", [])
        if not results:
            break

        records.extend(results)
        logger.info("Fetched %d / %d", len(records), total_count)

        if max_records is not None and len(records) >= max_records:
            records = records[:max_records]
            break

        if len(records) >= total_count:
            break

        offset += PAGE_SIZE
        if sleep_between > 0:
            time.sleep(sleep_between)  # be polite to the public endpoint

    return records


def save_raw(records: list[dict[str, Any]], path: Path) -> None:
    """Persist the raw records list to a single JSON file on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    logger.info("Saved %d records to %s", len(records), path)
