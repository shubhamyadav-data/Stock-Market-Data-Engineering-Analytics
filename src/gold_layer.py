
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import PipelineConfig


KEY_COLUMNS = ["ticker", "trade_date"]

# Backward-compatible defaults used by existing tests.
GOLD_DIR = Path("data/gold")
WATERMARK_FILE = Path("data/watermark.json")


def get_next_start_date(
    silver_dir: Path,
    ticker: str,
    default_start: str,
    watermark_file: Path | None = None,
) -> str:
    """
    Use Silver as the source of truth for incremental extraction.
    Fall back to the watermark only when the ticker is absent in Silver.
    """

    silver_dir = Path(silver_dir)

    if silver_dir.exists():
        try:
            dataset = pq.ParquetDataset(
                silver_dir,
                filters=[("ticker", "==", ticker)],
            )

            df = dataset.read(
                columns=["trade_date"],
            ).to_pandas()

        except Exception as exc:
            raise RuntimeError(
                f"Could not read Silver data for {ticker}: {exc}"
            ) from exc

        if not df.empty:
            max_dt = pd.to_datetime(
                df["trade_date"],
                utc=True,
            ).max()

            return (
                max_dt + timedelta(days=1)
            ).strftime("%Y-%m-%d")

    watermark_file = Path(
        watermark_file or WATERMARK_FILE
    )

    if watermark_file.exists():
        try:
            watermarks = json.loads(
                watermark_file.read_text(
                    encoding="utf-8"
                )
            )

            if ticker in watermarks:
                last_dt = pd.to_datetime(
                    watermarks[ticker],
                    utc=True,
                )

                return (
                    last_dt + timedelta(days=1)
                ).strftime("%Y-%m-%d")

        except (
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ):
            pass

    return default_start


def calc_rsi(
    series: pd.Series,
    period: int = 14,
) -> pd.Series:
    """
    Calculate RSI using rolling average gains and losses.
    """

    delta = series.diff()

    gain = delta.clip(
        lower=0
    ).rolling(
        period,
        min_periods=period,
    ).mean()

    loss = (-delta.clip(
        upper=0
    )).rolling(
        period,
        min_periods=period,
    ).mean()

    rs = gain / loss.replace(
        0,
        np.nan,
    )

    rsi = 100.0 - (
        100.0 / (1.0 + rs)
    )

    # Handle zero-loss, zero-gain and unchanged-price cases.
    rsi = rsi.mask(
        (loss == 0) & (gain > 0),
        100.0,
    )

    rsi = rsi.mask(
        (gain == 0) & (loss > 0),
        0.0,
    )

    rsi = rsi.mask(
        (gain == 0) & (loss == 0),
        50.0,
    )

    return rsi


def build_gold_mart(
    silver_dir: Path | None = None,
    gold_dir: Path | None = None,
    watermark_file: Path | None = None,
) -> pd.DataFrame:
    """
    Build the Gold analytical mart from Silver Parquet data.
    """

    config = PipelineConfig()

    silver_dir = Path(
        silver_dir or config.local_processed_dir
    )

    gold_dir = Path(
        gold_dir or GOLD_DIR
    )

    watermark_file = Path(
        watermark_file or WATERMARK_FILE
    )

    if not silver_dir.exists():
        raise FileNotFoundError(
            f"Silver directory not found: {silver_dir}"
        )

    df = pq.ParquetDataset(
        silver_dir
    ).read().to_pandas()

    if df.empty:
        return df

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        utc=True,
    )

    # Compatibility fallback: resolve duplicate keys deterministically.
    # The active repaired Silver dataset should already be unique.
    if df.duplicated(KEY_COLUMNS).any():
        df = (
            df.sort_values(
                KEY_COLUMNS,
                kind="stable",
            )
            .drop_duplicates(
                subset=KEY_COLUMNS,
                keep="last",
            )
            .reset_index(drop=True)
        )

    df = df.sort_values(
        KEY_COLUMNS,
        kind="stable",
    ).reset_index(drop=True)

    grouped = df.groupby(
        "ticker",
        group_keys=False,
    )

    # Daily percentage return.
    df["daily_return_pct"] = (
        grouped["close"].pct_change() * 100.0
    )

    # Simple moving averages.
    df["sma_20"] = grouped["close"].transform(
        lambda s: s.rolling(
            20,
            min_periods=1,
        ).mean()
    )

    df["sma_50"] = grouped["close"].transform(
        lambda s: s.rolling(
            50,
            min_periods=1,
        ).mean()
    )

    df["sma_200"] = grouped["close"].transform(
        lambda s: s.rolling(
            200,
            min_periods=1,
        ).mean()
    )

    # Annualized rolling volatility.
    df["volatility_30d"] = grouped[
        "daily_return_pct"
    ].transform(
        lambda s: (
            s.rolling(
                30,
                min_periods=5,
            ).std()
            * np.sqrt(252)
        )
    )

    # RSI-14.
    df["rsi_14"] = grouped["close"].transform(
        calc_rsi
    )

    # Trend classification.
    df["trend_signal"] = np.where(
        df["sma_50"] > df["sma_200"],
        "BULLISH",
        "BEARISH",
    )

    df["gold_updated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    # Write Gold dataset.
    gold_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        gold_dir,
        engine="pyarrow",
        compression="snappy",
        partition_cols=["ticker"],
        index=False,
        existing_data_behavior="delete_matching",
    )

    # Update per-ticker watermarks.
    watermarks = (
        df.groupby("ticker")["trade_date"]
        .max()
        .dt.strftime("%Y-%m-%d")
        .to_dict()
    )

    watermark_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_watermark = watermark_file.with_suffix(
        ".tmp"
    )

    temp_watermark.write_text(
        json.dumps(
            watermarks,
            indent=2,
        ),
        encoding="utf-8",
    )

    temp_watermark.replace(
        watermark_file
    )

    return df
