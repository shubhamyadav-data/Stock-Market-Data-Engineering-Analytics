import logging

import pandas as pd
import yfinance as yf
import streamlit as st
from src.config import PipelineConfig

logger = logging.getLogger(__name__)

try:
    import awswrangler as wr
    AWSWRANGLER_AVAILABLE = True
except ImportError:
    AWSWRANGLER_AVAILABLE = False

config = PipelineConfig()


@st.cache_data(ttl=300)
def load_ohlcv_from_lakehouse(symbol: str, use_athena: bool = False) -> pd.DataFrame:
    """
    Reads historical OHLCV bars from Silver Parquet (local or AWS Athena).
    Returns a DataFrame formatted identically to yfinance history().
    """
    if use_athena:
        if not AWSWRANGLER_AVAILABLE:
            raise RuntimeError("awswrangler is required for AWS Athena queries.")
        sql = f"""
        SELECT trade_date, open, high, low, close, adj_close, volume
        FROM {config.glue_database}.{config.glue_table}
        WHERE ticker = '{symbol}'
        ORDER BY trade_date ASC
        """
        df = wr.athena.read_sql_query(
            sql=sql,
            database=config.glue_database,
            ctas_approach=False,
        )
    else:
        if not config.local_processed_dir.exists():
            return pd.DataFrame()
        df = pd.read_parquet(
            config.local_processed_dir,
            filters=[("ticker", "==", symbol)],
        )

    if df.empty:
        return pd.DataFrame()

    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None)
    df = df.sort_values("trade_date").set_index("trade_date")

    df = df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "adj_close": "Adj Close",
            "volume": "Volume",
        }
    )
    return df[["Open", "High", "Low", "Close", "Volume"]]


@st.cache_data(ttl=3600)
def get_stock_metadata(symbol: str) -> tuple[dict, list]:
    """Fetches company fundamentals & news metadata with graceful fallback."""
    try:
        tk = yf.Ticker(symbol)
    except Exception as exc:
        logger.warning("Failed to create Yahoo Finance ticker for %s: %s", symbol, exc)
        return {"longName": symbol, "currency": "INR", "exchange": "NSE"}, []

    try:
        info = dict(tk.info or {})
    except Exception as exc:
        logger.warning("Failed to fetch Yahoo Finance metadata for %s: %s", symbol, exc)
        info = {}

    try:
        news = list(tk.news or [])
    except Exception as exc:
        logger.warning("Failed to fetch Yahoo Finance news for %s: %s", symbol, exc)
        news = []

    info.setdefault("longName", symbol)
    info.setdefault("currency", "INR")
    info.setdefault("exchange", "NSE")
    return info, news