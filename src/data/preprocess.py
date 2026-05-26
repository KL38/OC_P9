"""Pre-processing of OpenAgenda records.

The pipeline keeps every field returned by the API (no field selection),
flattens nested objects (e.g. ``location.city`` → ``location_city``),
strips HTML from rich-text columns, parses dates, and drops rows that
cannot be indexed (no description and/or no start date).

Field selection for the vector store happens later, in the indexing step.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

# Some text columns hold plain URLs rather than HTML; bs4 warns on those,
# but the parse still returns the correct text. Silence the spurious noise.
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

logger = logging.getLogger(__name__)


def clean_html(text: Any) -> str:
    """Return plain text stripped of HTML tags, or empty string when null/empty."""
    if not text or not isinstance(text, str):
        return ""
    return BeautifulSoup(text, "html.parser").get_text(separator=" ", strip=True)


def flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    """Flatten one level of nested dicts using ``parent_child`` keys."""
    flat: dict[str, Any] = {}
    for key, value in record.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                flat[f"{key}_{subkey}"] = subvalue
        else:
            flat[key] = value
    return flat


def to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of (possibly nested) records to a flat DataFrame."""
    return pd.DataFrame([flatten_record(r) for r in records])


# Columns that may contain HTML in OpenAgenda payloads.
HTML_COLUMNS: tuple[str, ...] = (
    "description_fr",
    "longdescription_fr",
    "description_en",
    "longdescription_en",
    "conditions_fr",
    "conditions_en",
)


def clean_text_columns(df: pd.DataFrame, columns: tuple[str, ...] = HTML_COLUMNS) -> pd.DataFrame:
    """Strip HTML markup from the text columns that may contain it."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].apply(clean_html)
    return df


DATE_COLUMNS: tuple[str, ...] = (
    "firstdate_begin",
    "firstdate_end",
    "lastdate_begin",
    "lastdate_end",
)


def normalize_dates(df: pd.DataFrame, columns: tuple[str, ...] = DATE_COLUMNS) -> pd.DataFrame:
    """Parse known date columns to timezone-aware pandas datetimes (UTC)."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    return df


def filter_valid(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows unusable for the RAG: no description text OR no start date."""
    has_desc = pd.Series(False, index=df.index)
    for col in ("description_fr", "longdescription_fr"):
        if col in df.columns:
            has_desc = has_desc | df[col].fillna("").astype(str).str.strip().ne("")

    has_date = pd.Series(True, index=df.index)
    if "firstdate_begin" in df.columns:
        has_date = df["firstdate_begin"].notna()

    return df[has_desc & has_date].reset_index(drop=True)


def preprocess(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Run the full pre-processing pipeline on raw API records."""
    df = to_dataframe(records)
    logger.info("Loaded %d records into DataFrame (%d columns)", len(df), df.shape[1])
    df = clean_text_columns(df)
    df = normalize_dates(df)
    before = len(df)
    df = filter_valid(df)
    logger.info("Kept %d / %d records after filtering", len(df), before)
    return df
