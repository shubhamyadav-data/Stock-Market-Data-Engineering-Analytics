
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.gold_layer import build_gold_mart, get_next_start_date
from src.main import build_parser


@pytest.fixture
def sample_silver_dir(tmp_path: Path) -> Path:
    silver_dir = tmp_path / "processed"
    silver_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2026-01-01", periods=60, freq="B")

    df = pd.DataFrame(
        {
            "ticker": ["RELIANCE.NS"] * 60,
            "trade_date": dates,
            "open": np.linspace(2800, 3000, 60),
            "high": np.linspace(2820, 3020, 60),
            "low": np.linspace(2780, 2980, 60),
            "close": np.linspace(2810, 3010, 60),
            "volume": [1_500_000] * 60,
        }
    )

    # Inject a duplicate row to verify deduplication.
    df_with_dup = pd.concat(
        [df, df.iloc[[-1]]],
        ignore_index=True,
    )

    df_with_dup.to_parquet(
        silver_dir / "part-0.parquet",
        index=False,
    )

    return silver_dir


def build_rsi_for_prices(
    prices: list[float],
    tmp_path: Path,
    monkeypatch,
) -> pd.Series:
    """Build a temporary Gold dataset and return its RSI values."""

    silver_dir = tmp_path / "processed"
    silver_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        {
            "ticker": ["TEST.NS"] * len(prices),
            "trade_date": pd.date_range(
                "2026-01-01",
                periods=len(prices),
                freq="D",
            ),
            "close": prices,
        }
    )

    df.to_parquet(
        silver_dir / "part-0.parquet",
        index=False,
    )

    monkeypatch.setattr(
        "src.gold_layer.GOLD_DIR",
        tmp_path / "gold",
    )

    monkeypatch.setattr(
        "src.gold_layer.WATERMARK_FILE",
        tmp_path / "watermark.json",
    )

    gold_df = build_gold_mart(silver_dir)

    return gold_df["rsi_14"]


def test_gold_mart_deduplication_and_kpis(
    sample_silver_dir: Path,
    monkeypatch,
    tmp_path: Path,
):
    gold_out = tmp_path / "gold"
    watermark_out = tmp_path / "watermark.json"

    monkeypatch.setattr(
        "src.gold_layer.GOLD_DIR",
        gold_out,
    )

    monkeypatch.setattr(
        "src.gold_layer.WATERMARK_FILE",
        watermark_out,
    )

    gold_df = build_gold_mart(sample_silver_dir)

    # 61 input rows with 1 duplicate -> 60 unique rows.
    assert len(gold_df) == 60

    expected_columns = {
        "sma_20",
        "sma_50",
        "sma_200",
        "rsi_14",
        "volatility_30d",
        "trend_signal",
    }

    assert expected_columns.issubset(gold_df.columns)

    assert watermark_out.exists()

    watermarks = json.loads(
        watermark_out.read_text(encoding="utf-8")
    )

    assert "RELIANCE.NS" in watermarks


def test_incremental_watermark_advances_one_day(
    sample_silver_dir: Path,
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setattr(
        "src.gold_layer.WATERMARK_FILE",
        tmp_path / "missing_watermark.json",
    )

    next_start = get_next_start_date(
        sample_silver_dir,
        "RELIANCE.NS",
        "2020-01-01",
    )

    assert next_start == "2026-03-26"


def test_silver_takes_priority_over_stale_watermark(
    sample_silver_dir: Path,
    monkeypatch,
    tmp_path: Path,
):
    watermark_file = tmp_path / "watermark.json"

    watermark_file.write_text(
        json.dumps(
            {
                "RELIANCE.NS": "2026-02-01",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "src.gold_layer.WATERMARK_FILE",
        watermark_file,
    )

    next_start = get_next_start_date(
        sample_silver_dir,
        "RELIANCE.NS",
        "2020-01-01",
    )

    # Silver contains data through 2026-03-25.
    # The stale watermark must not override it.
    assert next_start == "2026-03-26"


def test_watermark_is_used_when_ticker_is_missing_from_silver(
    tmp_path: Path,
    monkeypatch,
):
    silver_dir = tmp_path / "processed"
    silver_dir.mkdir(parents=True, exist_ok=True)

    # Silver contains another ticker, but not the requested ticker.
    other_ticker_df = pd.DataFrame(
        {
            "ticker": ["TCS.NS"],
            "trade_date": pd.to_datetime(["2026-03-20"]),
        }
    )

    other_ticker_df.to_parquet(
        silver_dir / "part-0.parquet",
        index=False,
    )

    watermark_file = tmp_path / "watermark.json"

    watermark_file.write_text(
        json.dumps(
            {
                "RELIANCE.NS": "2026-03-24",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "src.gold_layer.WATERMARK_FILE",
        watermark_file,
    )

    next_start = get_next_start_date(
        silver_dir,
        "RELIANCE.NS",
        "2020-01-01",
    )

    assert next_start == "2026-03-25"


def test_default_start_used_when_silver_and_watermark_have_no_ticker(
    tmp_path: Path,
    monkeypatch,
):
    silver_dir = tmp_path / "processed"
    silver_dir.mkdir(parents=True, exist_ok=True)

    # Silver contains another ticker only.
    other_ticker_df = pd.DataFrame(
        {
            "ticker": ["TCS.NS"],
            "trade_date": pd.to_datetime(["2026-03-20"]),
        }
    )

    other_ticker_df.to_parquet(
        silver_dir / "part-0.parquet",
        index=False,
    )

    watermark_file = tmp_path / "watermark.json"

    watermark_file.write_text(
        json.dumps(
            {
                "TCS.NS": "2026-03-20",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "src.gold_layer.WATERMARK_FILE",
        watermark_file,
    )

    next_start = get_next_start_date(
        silver_dir,
        "RELIANCE.NS",
        "2024-01-01",
    )

    assert next_start == "2024-01-01"


def test_rsi_initial_14_values_are_missing(
    tmp_path: Path,
    monkeypatch,
):
    prices = list(np.arange(100, 120, dtype=float))

    rsi = build_rsi_for_prices(
        prices,
        tmp_path,
        monkeypatch,
    )

    assert rsi.iloc[:14].isna().all()
    assert rsi.iloc[14:].notna().all()


def test_rsi_is_100_when_prices_only_increase(
    tmp_path: Path,
    monkeypatch,
):
    prices = list(np.arange(100, 130, dtype=float))

    rsi = build_rsi_for_prices(
        prices,
        tmp_path,
        monkeypatch,
    )

    assert (rsi.iloc[14:] == 100.0).all()


def test_rsi_is_zero_when_prices_only_decrease(
    tmp_path: Path,
    monkeypatch,
):
    prices = list(np.arange(130, 100, -1, dtype=float))

    rsi = build_rsi_for_prices(
        prices,
        tmp_path,
        monkeypatch,
    )

    assert (rsi.iloc[14:] == 0.0).all()


def test_rsi_is_50_when_prices_do_not_change(
    tmp_path: Path,
    monkeypatch,
):
    prices = [100.0] * 30

    rsi = build_rsi_for_prices(
        prices,
        tmp_path,
        monkeypatch,
    )

    assert (rsi.iloc[14:] == 50.0).all()


def test_rsi_values_stay_between_zero_and_100(
    tmp_path: Path,
    monkeypatch,
):
    prices = [
        100, 102, 101, 105, 103,
        106, 104, 108, 107, 110,
        105, 109, 103, 111, 108,
        112, 106, 114, 109, 115,
        110, 117, 113, 118, 112,
        120, 115, 121, 116, 123,
    ]

    rsi = build_rsi_for_prices(
        prices,
        tmp_path,
        monkeypatch,
    )

    valid_rsi = rsi.dropna()

    assert not valid_rsi.empty
    assert valid_rsi.between(0, 100).all()


def test_etl_cli_defaults_to_local_mode():
    args = build_parser().parse_args(
        [
            "--symbols",
            "RELIANCE.NS",
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-31",
        ]
    )

    assert args.local_only is True


def test_etl_cli_requires_explicit_aws_opt_in():
    args = build_parser().parse_args(
        [
            "--symbols",
            "RELIANCE.NS",
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-31",
            "--upload-to-aws",
        ]
    )

    assert args.local_only is False
