"""Unit tests for ``src.data.preprocess``."""
from __future__ import annotations

import pandas as pd

from src.data.preprocess import (
    clean_html,
    filter_valid,
    flatten_record,
    normalize_dates,
    preprocess,
    to_dataframe,
)


def test_clean_html_strips_tags():
    assert clean_html("<p>Hello <b>world</b></p>") == "Hello world"


def test_clean_html_handles_none_and_empty():
    assert clean_html(None) == ""
    assert clean_html("") == ""
    assert clean_html(123) == ""  # non-string input


def test_flatten_record_flattens_one_level_of_nesting():
    record = {
        "uid": "1",
        "title_fr": "Concert",
        "location": {"city": "Lyon", "name": "Halle Tony Garnier"},
    }
    flat = flatten_record(record)
    assert flat["uid"] == "1"
    assert flat["location_city"] == "Lyon"
    assert flat["location_name"] == "Halle Tony Garnier"
    assert "location" not in flat


def test_flatten_record_keeps_scalar_fields_as_is():
    flat = flatten_record({"uid": "1", "keywords": ["a", "b"]})
    assert flat == {"uid": "1", "keywords": ["a", "b"]}


def test_to_dataframe_creates_columns_from_flattened_keys():
    records = [
        {"uid": "1", "location": {"city": "Lyon"}},
        {"uid": "2", "location": {"city": "Lyon"}},
    ]
    df = to_dataframe(records)
    assert set(df.columns) == {"uid", "location_city"}
    assert df["location_city"].tolist() == ["Lyon", "Lyon"]


def test_normalize_dates_parses_iso_and_marks_invalid_nat():
    df = pd.DataFrame({"firstdate_begin": ["2025-06-15T20:00:00+02:00", "not-a-date"]})
    out = normalize_dates(df)
    assert pd.notna(out["firstdate_begin"].iloc[0])
    assert pd.isna(out["firstdate_begin"].iloc[1])


def test_filter_valid_drops_rows_with_no_description():
    df = pd.DataFrame(
        {
            "description_fr": ["A real event", "", None],
            "longdescription_fr": ["", "", None],
            "firstdate_begin": pd.to_datetime(
                ["2025-06-15", "2025-07-01", "2025-08-01"], utc=True
            ),
        }
    )
    out = filter_valid(df)
    assert len(out) == 1
    assert out["description_fr"].iloc[0] == "A real event"


def test_filter_valid_drops_rows_with_no_start_date():
    df = pd.DataFrame(
        {
            "description_fr": ["A real event", "Another"],
            "firstdate_begin": pd.to_datetime(["2025-06-15", None], utc=True),
        }
    )
    out = filter_valid(df)
    assert len(out) == 1
    assert out["description_fr"].iloc[0] == "A real event"


def test_preprocess_pipeline_end_to_end():
    records = [
        {
            "uid": "1",
            "title_fr": "Concert",
            "description_fr": "<p>Beau concert</p>",
            "longdescription_fr": "Détails",
            "firstdate_begin": "2025-06-15T20:00:00+02:00",
            "location": {"city": "Lyon"},
        },
        # Dropped: empty descriptions.
        {
            "uid": "2",
            "description_fr": "",
            "longdescription_fr": "",
            "firstdate_begin": "2025-07-01T20:00:00+02:00",
        },
        # Dropped: missing date.
        {
            "uid": "3",
            "description_fr": "Has text but no date",
            "longdescription_fr": "",
            "firstdate_begin": None,
        },
    ]
    df = preprocess(records)
    assert len(df) == 1
    assert df["uid"].iloc[0] == "1"
    assert df["description_fr"].iloc[0] == "Beau concert"  # HTML stripped
    assert df["location_city"].iloc[0] == "Lyon"           # flattened
