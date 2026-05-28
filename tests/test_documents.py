"""Unit tests for src/rag/documents.py."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.rag.documents import (
    LOCATION_DESC_MAX_CHARS,
    _format_when,
    _validate_canonicalurl,
    build_metadata,
    build_page_content,
    events_to_documents,
    parse_json_label,
)


# ---------- parse_json_label ----------

def test_parse_json_label_with_plain_string_label():
    """The Open Agenda JSON sometimes stores label as a plain string."""
    raw = json.dumps({"id": 1, "label": "Sur place"})
    assert parse_json_label(raw) == "Sur place"


def test_parse_json_label_with_multilingual_dict_label():
    """The Open Agenda JSON sometimes stores label as a multilingual dict."""
    raw = json.dumps(
        {"id": 1, "label": {"fr": "Programmé", "en": "Scheduled", "es": "Programado"}}
    )
    assert parse_json_label(raw) == "Programmé"


def test_parse_json_label_returns_none_for_na():
    assert parse_json_label(None) is None
    assert parse_json_label(pd.NA) is None
    assert parse_json_label(float("nan")) is None


def test_parse_json_label_returns_none_for_malformed_json():
    assert parse_json_label("not a json {") is None
    assert parse_json_label("{}") is None  # no "label" key


# ---------- Fixtures inspired by real Open Agenda events ----------

@pytest.fixture
def complete_row() -> pd.Series:
    """A row with all the fields populated (modelled on Centre Berthelot)."""
    return pd.Series(
        {
            "uid": "1549624",
            "canonicalurl": "https://openagenda.com/jea-2026/events/example",
            "title_fr": "L'art gaulois, les vases peints des Arvernes",
            "description_fr": "L'art gaulois, les vases peints des Arvernes",
            "longdescription_fr": "Atelier proposé par l'INRAP. Venez observer et reproduire les vases peints arvernes.",
            "conditions_fr": "Animation libre et gratuite, conseillée à partir de 6 ans.",
            "keywords_fr": np.array(["archéologie", "atelier"], dtype=object),
            "firstdate_begin": pd.Timestamp("2026-06-13 09:00:00", tz="UTC"),
            "lastdate_begin": pd.Timestamp("2026-06-14 09:00:00", tz="UTC"),
            "lastdate_end": pd.Timestamp("2026-06-14 16:00:00", tz="UTC"),
            "updatedat": "2026-04-02T15:28:37+00:00",
            "accessibility_label_fr": np.array(
                ["handicap intellectuel", "handicap moteur"], dtype=object
            ),
            "location_coordinates_lon": 4.835798,
            "location_coordinates_lat": 45.747038,
            "location_name": "Village de l'archéologie de Lyon - Centre Berthelot",
            "location_district": "Lyon 7e Arrondissement",
            "location_city": "Lyon",
            "location_description_fr": "A" * 500,  # long, will be truncated
            "location_access_fr": "Métro B, arrêt Jean Macé",
            "attendancemode": json.dumps({"id": 1, "label": "Sur place"}),
            "status": json.dumps(
                {"id": 1, "label": {"fr": "Programmé", "en": "Scheduled"}}
            ),
            "originagenda_title": "Journées européennes de l'archéologie 2026 - France",
        }
    )


@pytest.fixture
def sparse_row() -> pd.Series:
    """A row with many optional fields missing (modelled on U Express Lyon)."""
    return pd.Series(
        {
            "uid": "67206235",
            "canonicalurl": "https://openagenda.com/jna2025/events/u-express",
            "title_fr": "Célébrons les Producteurs de chez nous",
            "description_fr": "1 don = 1 coup de pouce aux agriculteurs",
            "longdescription_fr": "Ce samedi 7 juin, votre magasin U vous propose de faire un don.",
            "conditions_fr": "Accès libre",
            "keywords_fr": pd.NA,
            "firstdate_begin": pd.Timestamp("2025-06-07 07:00:00", tz="UTC"),
            "lastdate_begin": pd.Timestamp("2025-06-07 07:00:00", tz="UTC"),
            "lastdate_end": pd.Timestamp("2025-06-07 17:00:00", tz="UTC"),
            "updatedat": "2025-05-27T15:40:31+00:00",
            "accessibility_label_fr": pd.NA,
            "location_coordinates_lon": 4.847523,
            "location_coordinates_lat": 45.749176,
            "location_name": "U Express Lyon Saint Louis",
            "location_district": "La Guillotière",
            "location_city": "Lyon",
            "location_description_fr": pd.NA,
            "location_access_fr": pd.NA,
            "attendancemode": json.dumps(
                {"id": 1, "label": {"fr": "Sur place", "en": "In situ"}}
            ),
            "status": json.dumps(
                {"id": 1, "label": {"fr": "Programmé", "en": "Scheduled"}}
            ),
            "originagenda_title": "Journées Nationales de l'Agriculture",
        }
    )


# ---------- build_page_content ----------

def test_build_page_content_includes_all_expected_labels(complete_row):
    content = build_page_content(complete_row)
    for expected_label in (
        "Titre",
        "Cadre",
        "Quand",
        "Où",
        "Description",
        "Détails",
        "Conditions",
        "Mots-clés",
        "Accessibilité",
        "Le lieu",
        "Accès",
    ):
        assert f"{expected_label} :" in content, f"missing label: {expected_label}"


def test_build_page_content_skips_empty_fields(sparse_row):
    content = build_page_content(sparse_row)
    # These should be present
    assert "Titre :" in content
    assert "Description :" in content
    # These should be skipped because their source is NA
    assert "Mots-clés :" not in content
    assert "Accessibilité :" not in content
    assert "Le lieu :" not in content
    assert "Accès :" not in content


def test_build_page_content_truncates_long_location_description(complete_row):
    content = build_page_content(complete_row)
    # The fixture has a 500-char location_description; we expect it truncated.
    location_line = next(line for line in content.splitlines() if line.startswith("Le lieu :"))
    location_value = location_line[len("Le lieu : "):]
    assert len(location_value) == LOCATION_DESC_MAX_CHARS


def test_build_page_content_joins_keywords_numpy_array(complete_row):
    content = build_page_content(complete_row)
    assert "Mots-clés : archéologie, atelier" in content


def test_build_page_content_combines_location_parts(complete_row):
    content = build_page_content(complete_row)
    # Expect "Où : <name> (<district>, <city>)"
    assert "Centre Berthelot" in content
    assert "(Lyon 7e Arrondissement, Lyon)" in content


# ---------- build_metadata ----------

def test_build_metadata_has_all_expected_keys(complete_row):
    metadata = build_metadata(complete_row)
    expected = {
        "uid",
        "canonicalurl",
        "title_fr",
        "firstdate_begin_ts",
        "lastdate_begin_ts",
        "lastdate_end_ts",
        "updatedat",
        "location_name",
        "location_district",
        "location_city",
        "location_coordinates_lon",
        "location_coordinates_lat",
        "status_label",
        "attendancemode_label",
    }
    assert set(metadata.keys()) == expected


def test_build_metadata_timestamps_are_coherent(complete_row):
    metadata = build_metadata(complete_row)
    assert metadata["firstdate_begin_ts"] < metadata["lastdate_end_ts"]


def test_build_metadata_parses_json_labels(complete_row):
    metadata = build_metadata(complete_row)
    assert metadata["status_label"] == "Programmé"
    assert metadata["attendancemode_label"] == "Sur place"


def test_build_metadata_uid_is_string(complete_row):
    metadata = build_metadata(complete_row)
    assert isinstance(metadata["uid"], str)


# ---------- events_to_documents ----------

def test_events_to_documents_round_trip(complete_row, sparse_row):
    df = pd.DataFrame([complete_row, sparse_row])
    documents = events_to_documents(df)

    assert len(documents) == 2
    for doc in documents:
        assert doc.page_content.strip()  # non-empty
        assert doc.metadata["uid"]  # non-empty
        assert "firstdate_begin_ts" in doc.metadata


# ---------- Robustness improvements (Tier 1 corrections) ----------

def test_parse_json_label_accepts_already_parsed_dict():
    """Pandas/pyarrow can sometimes deserialise JSON columns automatically."""
    already_parsed = {"id": 1, "label": {"fr": "Programmé", "en": "Scheduled"}}
    assert parse_json_label(already_parsed) == "Programmé"


def test_build_metadata_handles_nat_timestamps(complete_row):
    """A NaT in firstdate_begin or lastdate_end must yield None, not crash."""
    complete_row["firstdate_begin"] = pd.NaT
    metadata = build_metadata(complete_row)
    assert metadata["firstdate_begin_ts"] is None
    assert metadata["lastdate_end_ts"] is not None  # the other one is still valid


def test_build_page_content_skips_nan_description(complete_row):
    """A NaN in description_fr must NOT show up as the literal string 'nan'."""
    complete_row["description_fr"] = float("nan")
    content = build_page_content(complete_row)
    assert "Description : nan" not in content


def test_events_to_documents_rejects_missing_columns(complete_row):
    """Schema validation must fail fast on a renamed/removed source column."""
    df = pd.DataFrame([complete_row])
    df = df.drop(columns=["canonicalurl"])
    with pytest.raises(ValueError, match="missing required columns"):
        events_to_documents(df)


# ---------- _format_when (Europe/Paris display) ----------

def test_format_when_multi_day_with_paris_time():
    """UTC timestamps must be displayed in Europe/Paris and span both days."""
    start = pd.Timestamp("2026-06-13 09:00:00", tz="UTC")  # → 11:00 Paris (CEST)
    end = pd.Timestamp("2026-06-14 16:00:00", tz="UTC")    # → 18:00 Paris (CEST)
    formatted = _format_when(start, end)
    assert formatted == "Du 13 juin 2026 à 11h00 au 14 juin 2026 à 18h00"


def test_format_when_same_day_uses_compact_form():
    """A single-day event must use the 'Le X de HH:MM à HH:MM' form."""
    start = pd.Timestamp("2025-06-07 07:00:00", tz="UTC")  # → 09:00 Paris (CEST)
    end = pd.Timestamp("2025-06-07 17:00:00", tz="UTC")    # → 19:00 Paris (CEST)
    formatted = _format_when(start, end)
    assert formatted == "Le 7 juin 2025 de 09h00 à 19h00"


def test_format_when_returns_none_on_nat():
    """A NaT bound must yield None so the field is skipped in page_content."""
    assert _format_when(pd.NaT, pd.Timestamp("2026-06-13", tz="UTC")) is None
    assert _format_when(pd.Timestamp("2026-06-13", tz="UTC"), pd.NaT) is None


def test_build_page_content_has_year_in_when(complete_row):
    """The 'Quand' line must contain an explicit year (regression fix)."""
    content = build_page_content(complete_row)
    when_line = next(line for line in content.splitlines() if line.startswith("Quand :"))
    assert "2026" in when_line


def test_build_metadata_includes_lastdate_begin_ts(complete_row):
    metadata = build_metadata(complete_row)
    assert "lastdate_begin_ts" in metadata
    # lastdate_begin (jour 2) > firstdate_begin (jour 1)
    assert metadata["lastdate_begin_ts"] > metadata["firstdate_begin_ts"]


# ---------- _validate_canonicalurl ----------

def test_validate_canonicalurl_accepts_openagenda_https():
    url = "https://openagenda.com/jea-2026/events/example"
    assert _validate_canonicalurl(url) == url


def test_validate_canonicalurl_accepts_www_subdomain():
    url = "https://www.openagenda.com/path"
    assert _validate_canonicalurl(url) == url


def test_validate_canonicalurl_rejects_other_host():
    assert _validate_canonicalurl("https://evil.example.com/path") is None


def test_validate_canonicalurl_rejects_javascript_scheme():
    assert _validate_canonicalurl("javascript:alert('xss')") is None


def test_validate_canonicalurl_rejects_non_string():
    assert _validate_canonicalurl(None) is None
    assert _validate_canonicalurl(42) is None
    assert _validate_canonicalurl("") is None


def test_validate_canonicalurl_rejects_malformed():
    assert _validate_canonicalurl("not a url") is None
    assert _validate_canonicalurl("ftp://openagenda.com/path") is None


def test_build_metadata_drops_untrusted_url_to_none(complete_row, caplog):
    complete_row["canonicalurl"] = "https://phishing.example/abc"
    with caplog.at_level("WARNING"):
        metadata = build_metadata(complete_row)
    assert metadata["canonicalurl"] is None
    assert any("invalid or untrusted canonicalurl" in r.message for r in caplog.records)


def test_build_metadata_keeps_valid_openagenda_url(complete_row):
    metadata = build_metadata(complete_row)
    assert metadata["canonicalurl"] == complete_row["canonicalurl"]
