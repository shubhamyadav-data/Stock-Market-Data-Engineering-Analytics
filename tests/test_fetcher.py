
import pandas as pd
import pytest

from src.fetcher import (
    RateLimitOrTransientError,
    _download_with_retry,
    fetch_historical_batch,
)


def sample_dataframe():
    return pd.DataFrame(
        {
            "Close": [100.0, 101.0],
            "Volume": [1000, 1200],
        },
        index=pd.date_range("2026-12-01", periods=2),
    )


def test_fetcher_uses_individual_start_dates(monkeypatch):
    calls = []

    def fake_download(symbol, start_date, end_date, max_retries):
        calls.append((symbol, start_date, end_date))
        return sample_dataframe()

    monkeypatch.setattr(
        "src.fetcher._download_with_retry",
        fake_download,
    )

    results, failures = fetch_historical_batch(
        symbols=["RELIANCE.NS", "TCS.NS"],
        start_date={
            "RELIANCE.NS": "2026-12-03",
            "TCS.NS": "2026-12-04",
        },
        end_date="2026-12-10",
        delay_sec=0,
    )

    assert calls == [
        ("RELIANCE.NS", "2026-12-03", "2026-12-10"),
        ("TCS.NS", "2026-12-04", "2026-12-10"),
    ]
    assert len(results) == 2
    assert failures == {}


def test_fetcher_supports_shared_start_date(monkeypatch):
    calls = []

    def fake_download(symbol, start_date, end_date, max_retries):
        calls.append(start_date)
        return sample_dataframe()

    monkeypatch.setattr(
        "src.fetcher._download_with_retry",
        fake_download,
    )

    results, failures = fetch_historical_batch(
        symbols=["RELIANCE.NS", "TCS.NS"],
        start_date="2026-12-03",
        end_date="2026-12-10",
        delay_sec=0,
    )

    assert calls == ["2026-12-03", "2026-12-03"]
    assert len(results) == 2
    assert failures == {}


def test_fetcher_records_missing_symbol_start_date(monkeypatch):
    def should_not_download(*args, **kwargs):
        pytest.fail("Download should not be called.")

    monkeypatch.setattr(
        "src.fetcher._download_with_retry",
        should_not_download,
    )

    results, failures = fetch_historical_batch(
        symbols=["RELIANCE.NS"],
        start_date={},
        end_date="2026-12-10",
        delay_sec=0,
    )

    assert results == {}
    assert "RELIANCE.NS" in failures


def test_fetcher_continues_after_one_symbol_fails(monkeypatch):
    def fake_download(symbol, start_date, end_date, max_retries):
        if symbol == "BAD.NS":
            raise ValueError("No data returned.")

        return sample_dataframe()

    monkeypatch.setattr(
        "src.fetcher._download_with_retry",
        fake_download,
    )

    results, failures = fetch_historical_batch(
        symbols=["BAD.NS", "TCS.NS"],
        start_date="2026-12-03",
        end_date="2026-12-10",
        delay_sec=0,
    )

    assert "BAD.NS" in failures
    assert "TCS.NS" in results
    assert len(results) == 1


def test_download_retry_retries_transient_errors(monkeypatch):
    attempts = {"count": 0}

    def fake_download_once(symbol, start_date, end_date):
        attempts["count"] += 1

        if attempts["count"] < 3:
            raise RateLimitOrTransientError("Temporary failure")

        return sample_dataframe()

    monkeypatch.setattr(
        "src.fetcher._download_once",
        fake_download_once,
    )

    monkeypatch.setattr(
        "src.fetcher.wait_exponential",
        lambda **kwargs: 0,
    )

    result = _download_with_retry(
        symbol="TCS.NS",
        start_date="2026-12-03",
        end_date="2026-12-10",
        max_retries=4,
    )

    assert attempts["count"] == 3
    assert not result.empty


def test_download_retry_does_not_retry_empty_data_errors(monkeypatch):
    attempts = {"count": 0}

    def fake_download_once(symbol, start_date, end_date):
        attempts["count"] += 1
        raise ValueError("No data returned.")

    monkeypatch.setattr(
        "src.fetcher._download_once",
        fake_download_once,
    )

    with pytest.raises(ValueError):
        _download_with_retry(
            symbol="TCS.NS",
            start_date="2026-12-03",
            end_date="2026-12-10",
            max_retries=4,
        )

    assert attempts["count"] == 1
