"""Unit tests for ``src.data.fetch`` — all network calls are mocked."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.data.fetch import PAGE_SIZE, fetch_all, fetch_page


def _mock_response(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


@patch("src.data.fetch.requests.get")
def test_fetch_page_returns_parsed_json(mock_get):
    mock_get.return_value = _mock_response(
        {"total_count": 5, "results": [{"uid": "1"}]}
    )

    result = fetch_page(offset=0, limit=100, where='location_city = "Lyon"')

    assert result["total_count"] == 5
    assert result["results"] == [{"uid": "1"}]
    assert mock_get.call_count == 1
    # The "where" filter should be forwarded as a query param.
    _, kwargs = mock_get.call_args
    assert kwargs["params"]["where"] == 'location_city = "Lyon"'
    assert kwargs["params"]["limit"] == 100
    assert kwargs["params"]["offset"] == 0


@patch("src.data.fetch.requests.get")
def test_fetch_all_paginates_until_total_count(mock_get):
    page_one = [{"uid": str(i)} for i in range(PAGE_SIZE)]
    page_two = [{"uid": str(i)} for i in range(PAGE_SIZE, 150)]
    mock_get.side_effect = [
        _mock_response({"total_count": 150, "results": page_one}),
        _mock_response({"total_count": 150, "results": page_two}),
    ]

    records = fetch_all(sleep_between=0)

    assert len(records) == 150
    assert mock_get.call_count == 2


@patch("src.data.fetch.requests.get")
def test_fetch_all_respects_max_records(mock_get):
    mock_get.return_value = _mock_response(
        {"total_count": 500, "results": [{"uid": str(i)} for i in range(PAGE_SIZE)]}
    )

    records = fetch_all(max_records=50, sleep_between=0)

    assert len(records) == 50
    # One call is enough since max_records < PAGE_SIZE.
    assert mock_get.call_count == 1


@patch("src.data.fetch.requests.get")
def test_fetch_all_stops_on_empty_results(mock_get):
    mock_get.return_value = _mock_response({"total_count": 0, "results": []})

    records = fetch_all(sleep_between=0)

    assert records == []
    assert mock_get.call_count == 1
