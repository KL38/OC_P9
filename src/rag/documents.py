"""Documents module — transform the events DataFrame into LangChain Documents.

The page_content is the embedded text (what the retriever matches against).
The metadata holds structured fields used for filtering and display.

See notebooks/00_dataset_exploration.ipynb section 5 for the rationale behind
the field selection.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from langchain_core.documents import Document

LOCATION_DESC_MAX_CHARS = 300

# Open Agenda is the only trusted data source for canonical URLs. Anything
# else (different host, non-http scheme, malformed string) is dropped at
# index-build time so it never reaches the LLM prompt and downstream UIs.
ALLOWED_URL_HOSTS = frozenset({"openagenda.com", "www.openagenda.com"})

# Open Agenda timestamps are stored in UTC. We render them in Europe/Paris so the
# embedded text (and any answer the LLM derives from it) reads in local time.
DISPLAY_TIMEZONE = "Europe/Paris"

MONTHS_FR = {
    1: "janvier",
    2: "février",
    3: "mars",
    4: "avril",
    5: "mai",
    6: "juin",
    7: "juillet",
    8: "août",
    9: "septembre",
    10: "octobre",
    11: "novembre",
    12: "décembre",
}

REQUIRED_COLUMNS = frozenset(
    {
        "uid",
        "canonicalurl",
        "title_fr",
        "firstdate_begin",
        "lastdate_begin",
        "lastdate_end",
        "updatedat",
        "location_name",
        "location_district",
        "location_city",
        "location_coordinates_lon",
        "location_coordinates_lat",
        "status",
        "attendancemode",
    }
)

logger = logging.getLogger(__name__)


def _is_na(value: Any) -> bool:
    """Robust NA check that handles scalars, numpy arrays and pandas NaT."""
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(result, (np.ndarray, pd.Series)):
        return bool(result.all())
    return bool(result)


def _ts(value: Any) -> float | None:
    """Convert a pandas Timestamp to UNIX epoch seconds, or None if NaT/NA.

    Without this guard, ``pd.NaT.timestamp()`` raises ``ValueError`` and crashes
    the whole ``events_to_documents`` call on the first bad row.
    """
    if _is_na(value):
        return None
    return value.timestamp()


def _format_when(firstdate_begin: Any, lastdate_end: Any) -> str | None:
    """Format a French human-readable date+time range, converted to Europe/Paris.

    Examples:
        Le 7 juin 2025 de 09h00 à 19h00
        Du 13 juin 2026 à 11h00 au 14 juin 2026 à 18h00

    Returns None if either bound is NaT/NA — the caller will skip the field.
    """
    if _is_na(firstdate_begin) or _is_na(lastdate_end):
        return None
    start = firstdate_begin.tz_convert(DISPLAY_TIMEZONE)
    end = lastdate_end.tz_convert(DISPLAY_TIMEZONE)

    def fmt_date(dt: Any) -> str:
        return f"{dt.day} {MONTHS_FR[dt.month]} {dt.year}"

    def fmt_time(dt: Any) -> str:
        return f"{dt.hour:02d}h{dt.minute:02d}"

    if start.date() == end.date():
        return f"Le {fmt_date(start)} de {fmt_time(start)} à {fmt_time(end)}"
    return (
        f"Du {fmt_date(start)} à {fmt_time(start)} "
        f"au {fmt_date(end)} à {fmt_time(end)}"
    )


def _join_array(value: Any) -> str | None:
    """Join a numpy array or list of strings into a comma-separated string.

    Returns None if the input is NA or empty.
    """
    if _is_na(value):
        return None
    if isinstance(value, np.ndarray):
        items = value.tolist()
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [value]
    items = [str(x) for x in items if x is not None and str(x).strip()]
    if not items:
        return None
    return ", ".join(items)


def _validate_canonicalurl(value: Any) -> str | None:
    """Return the URL if it is http(s) and points to an allowed host, else None.

    Open Agenda data is moderated but ultimately third-party. Validating the
    URL at ingestion blocks ``javascript:``, malformed strings, and rogue
    domains from ever being echoed by the LLM as a clickable source.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlparse(value)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.hostname not in ALLOWED_URL_HOSTS:
        return None
    return value


def parse_json_label(value: Any) -> str | None:
    """Extract the French label from an Open Agenda JSON field.

    Handles three input shapes:
    - JSON string: ``'{"label": "Sur place"}'`` or
      ``'{"label": {"fr": "Programmé", "en": "Scheduled"}}'``
    - Already-parsed dict (in case pandas/pyarrow deserialised the column)
    - NA / unsupported type → returns None
    """
    if _is_na(value):
        return None
    if isinstance(value, dict):
        parsed: Any = value
    elif isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return None
    else:
        return None
    label = parsed.get("label") if isinstance(parsed, dict) else None
    if isinstance(label, dict):
        return label.get("fr")
    if isinstance(label, str):
        return label
    return None


def build_page_content(row: pd.Series) -> str:
    """Compose the embedded text from one event row, skipping empty fields."""
    lines: list[str] = []

    def add(label: str, value: Any) -> None:
        if _is_na(value):  # also catches NaN floats which would print as "nan"
            return
        if isinstance(value, str) and not value.strip():
            return
        lines.append(f"{label} : {value}")

    add("Titre", row.get("title_fr"))
    add("Cadre", row.get("originagenda_title"))
    add("Quand", _format_when(row.get("firstdate_begin"), row.get("lastdate_end")))

    location_name = row.get("location_name")
    location_district = row.get("location_district")
    location_city = row.get("location_city")
    if not _is_na(location_name) and str(location_name).strip():
        location_parts = [str(location_name)]
        suffix_bits = [
            str(p)
            for p in (location_district, location_city)
            if not _is_na(p) and str(p).strip()
        ]
        if suffix_bits:
            location_parts.append(f"({', '.join(suffix_bits)})")
        add("Où", " ".join(location_parts))

    add("Description", row.get("description_fr"))
    add("Détails", row.get("longdescription_fr"))
    add("Conditions", row.get("conditions_fr"))

    keywords = _join_array(row.get("keywords_fr"))
    if keywords:
        add("Mots-clés", keywords)

    accessibility = _join_array(row.get("accessibility_label_fr"))
    if accessibility:
        add("Accessibilité", accessibility)

    location_desc = row.get("location_description_fr")
    if not _is_na(location_desc) and str(location_desc).strip():
        truncated = str(location_desc)[:LOCATION_DESC_MAX_CHARS]
        add("Le lieu", truncated)

    location_access = row.get("location_access_fr")
    if not _is_na(location_access) and str(location_access).strip():
        add("Accès", str(location_access))

    return "\n".join(lines)


def build_metadata(row: pd.Series) -> dict[str, Any]:
    """Compose the metadata dict for one event row.

    Timestamps are stored as Unix epoch seconds (float) to allow filter callables
    like `lambda m: m["lastdate_end_ts"] >= today_ts`.
    """
    canonicalurl = _validate_canonicalurl(row["canonicalurl"])
    if canonicalurl is None:
        logger.warning(
            "Event %s has an invalid or untrusted canonicalurl (%r) — set to None",
            row.get("uid"),
            row["canonicalurl"],
        )
    return {
        "uid": str(row["uid"]),
        "canonicalurl": canonicalurl,
        "title_fr": row["title_fr"],
        "firstdate_begin_ts": _ts(row["firstdate_begin"]),
        "lastdate_begin_ts": _ts(row["lastdate_begin"]),
        "lastdate_end_ts": _ts(row["lastdate_end"]),
        "updatedat": row["updatedat"],
        "location_name": row["location_name"],
        "location_district": row["location_district"],
        "location_city": row["location_city"],
        "location_coordinates_lon": float(row["location_coordinates_lon"]),
        "location_coordinates_lat": float(row["location_coordinates_lat"]),
        "status_label": parse_json_label(row["status"]),
        "attendancemode_label": parse_json_label(row["attendancemode"]),
    }


def events_to_documents(df: pd.DataFrame) -> list[Document]:
    """Convert the events DataFrame into a list of LangChain Documents.

    Validates the DataFrame schema up-front so that a renamed or missing source
    column fails fast with a clear message rather than a cryptic KeyError mid-loop.
    """
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"DataFrame is missing required columns: {sorted(missing)}"
        )
    documents = [
        Document(page_content=build_page_content(row), metadata=build_metadata(row))
        for _, row in df.iterrows()
    ]
    logger.info("Built %d documents from DataFrame", len(documents))
    return documents
