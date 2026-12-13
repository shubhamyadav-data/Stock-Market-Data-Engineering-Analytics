import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from src.config import PipelineConfig

st.set_page_config(page_title="Stock Lakehouse BI & Pipeline Monitor", layout="wide")
config = PipelineConfig()

@st.cache_data(ttl=300)
def load_curated_data() -> pd.DataFrame:
    df = pd.read_parquet(config.local_processed_dir)
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    return df.sort_values(["ticker", "trade_date"])

st.title("Stock Market Data Lakehouse — BI & Pipeline Monitor")

try:
    df = load_curated_data()
except Exception as e:
    st.error(f"No curated Parquet data found. Run `python -m src.main` first. ({e})")
    st.stop()

tab_bi, tab_de = st.tabs(["Stock & Technical BI Analysis", "Pipeline Health & Data Quality"])

# --- TAB 1: BI & TECHNICAL ANALYSIS ---
with tab_bi:
    tickers = sorted(df["ticker"].unique())
    selected_ticker = st.sidebar.selectbox("Select Ticker", tickers)

    t_df = df[df["ticker"] == selected_ticker].copy()
    t_df["sma_20"] = t_df["close"].rolling(20, min_periods=1).mean()
    t_df["daily_return"] = t_df["adj_close"].pct_change() * 100

    # KPI Row
    latest = t_df.iloc[-1]
    prev_close = t_df.iloc[-2]["close"] if len(t_df) > 1 else latest["close"]
    pct_change = ((latest["close"] - prev_close) / prev_close) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Close", f"{latest['close']:.2f}", f"{pct_change:+.2f}%")
    c2.metric("20-Day SMA", f"{latest['sma_20']:.2f}")
    c3.metric("Period High", f"{t_df['high'].max():.2f}")
    c4.metric("Total Volume", f"{t_df['volume'].sum():,}")

    # Candlestick + Volume Chart
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.05)
    fig.add_trace(
        go.Candlestick(
            x=t_df["trade_date"], open=t_df["open"], high=t_df["high"],
            low=t_df["low"], close=t_df["close"], name="OHLC"
        ),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=t_df["trade_date"], y=t_df["sma_20"], mode="lines", name="SMA 20", line=dict(color="orange")),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(x=t_df["trade_date"], y=t_df["volume"], name="Volume", marker_color="steelblue"),
        row=2, col=1
    )
    fig.update_layout(height=550, xaxis_rangeslider_visible=False, template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    # Multi-Ticker Comparison Table
    st.subheader("Watchlist Summary Comparison")
    summary = df.groupby("ticker").agg(
        records=("trade_date", "count"),
        min_date=("trade_date", "min"),
        max_date=("trade_date", "max"),
        avg_close=("close", "mean"),
        total_volume=("volume", "sum"),
    ).reset_index()
    st.dataframe(summary, use_container_width=True)

# --- TAB 2: DATA ENGINEERING OBSERVABILITY ---
with tab_de:
    st.subheader("Lakehouse Storage & Partition Metrics")
    raw_bytes = sum(f.stat().st_size for f in config.local_raw_dir.rglob("*.json"))
    parquet_bytes = sum(f.stat().st_size for f in config.local_processed_dir.rglob("*.parquet"))
    compression_ratio = (1 - (parquet_bytes / raw_bytes)) * 100 if raw_bytes > 0 else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Raw JSON Size (Bronze)", f"{raw_bytes / 1024:.1f} KB")
    m2.metric("Snappy Parquet Size (Silver)", f"{parquet_bytes / 1024:.1f} KB")
    m3.metric("Storage Compression Savings", f"{compression_ratio:.1f}%")

    st.subheader("Active Hive Partitions (year / month)")
    part_summary = df.groupby(["year", "month", "ticker"]).size().reset_index(name="row_count")
    st.dataframe(part_summary, use_container_width=True)