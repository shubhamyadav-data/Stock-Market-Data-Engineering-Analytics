# -*- coding: utf-8 -*-

# ─── Protobuf Compatibility Shim (TensorFlow 2.13.0 fix) ──────────────
import google.protobuf
if not hasattr(google.protobuf, 'runtime_version'):
    class _Domain:
        PUBLIC = 0
    class _RuntimeVersion:
        MAJOR, MINOR, PATCH, SUFFIX = 4, 25, 9, ''
        Domain = _Domain
        def __repr__(self): return f"{self.MAJOR}.{self.MINOR}.{self.PATCH}"
        @staticmethod
        def ValidateProtobufRuntimeVersion(*a, **k): return True
    google.protobuf.runtime_version = _RuntimeVersion()

# ─── Standard Imports ──────────────────────────────────────────────────
import streamlit as st
import html
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import warnings
import logging
from html import escape
from datetime import datetime, timedelta
import json
import os
from sklearn.preprocessing import MinMaxScaler
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ─── Path Guard & Data Lakehouse Imports ──────────────────────────────
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from src.lakehouse_reader import load_ohlcv_from_lakehouse, get_stock_metadata
    from src.config import PipelineConfig
    LAKEHOUSE_AVAILABLE = True
except Exception as _lh_err:
    LAKEHOUSE_AVAILABLE = False
    logger.warning(f"Lakehouse reader unavailable, falling back to live API: {_lh_err}")

from src.news import fetch_google_news_rss, resolve_fallback_news

# ─── TensorFlow / XGBoost (graceful fallback) ─────────────────────────
try:
    import tensorflow as tf
    import xgboost as xgb
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM, Dropout, GRU, Bidirectional, Conv1D, MaxPooling1D
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False
    tf = xgb = Sequential = Dense = LSTM = Dropout = GRU = None
    Bidirectional = Conv1D = MaxPooling1D = EarlyStopping = ReduceLROnPlateau = Adam = None

# ─── NSE Stocks ───────────────────────────────────────────────────────
try:
    from utils.nse_stocks import NSE_STOCKS
    NSE_STOCKS.setdefault('Jindal Steel & Power', 'JINDALSTEL.NS')
    NSE_STOCKS.setdefault('JSW Steel', 'JSWSTEEL.NS')
except ImportError:
    NSE_STOCKS = {
        'Reliance': 'RELIANCE.NS', 'TCS': 'TCS.NS', 'Infosys': 'INFY.NS',
        'HDFC Bank': 'HDFCBANK.NS', 'ICICI Bank': 'ICICIBANK.NS',
        'ITC': 'ITC.NS', 'State Bank of India': 'SBIN.NS', 'Wipro': 'WIPRO.NS',
        'Tata Steel': 'TATASTEEL.NS', 'Tata Motors': 'TATAMOTORS.NS',
        'Jindal Steel & Power': 'JINDALSTEL.NS', 'JSW Steel': 'JSWSTEEL.NS',
    }


# ─── No Commodity ETFs ────────────────────────────────────────────────
COMMODITY_STOCKS = {}
NSE_STOCKS_WITH_COMMODITIES = {**NSE_STOCKS, **COMMODITY_STOCKS}

# ─── News API ─────────────────────────────────────────────────────────
try:
    from newsapi.newsapi_client import NewsApiClient
    NEWSAPI_AVAILABLE = True
except ImportError:
    NEWSAPI_AVAILABLE = False

# Auto-configured NewsAPI key
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY", "")

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sentiment_analyzer = SentimentIntensityAnalyzer()

# ══════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Stock Market DataEngineering & Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════
#  MODERN FINTECH CSS — Dark Theme Design System
# ══════════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ── Root Variables ── */
:root {
    --bg-primary:    #0d1117;
    --bg-secondary:  #161b22;
    --bg-card:       #21262d;
    --text-primary:  #f0f6fc;
    --text-secondary:#c9d1d9;
    --text-muted:    #8b949e;
    --accent-green:  #3fb950;
    --accent-red:    #f85149;
    --accent-blue:   #58a6ff;
    --accent-orange: #f0883e;
    --accent-coral:  #f0883e;
    --border:        #30363d;
    --border-light:  #21262d;
}

/* ── Animations ── */
@keyframes fadeIn  { from{opacity:0}        to{opacity:1} }
@keyframes slideIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }
@keyframes ticker  { 0%{transform:translateX(0)} 100%{transform:translateX(-50%)} }
@keyframes pulse   { 0%,100%{opacity:1} 50%{opacity:0.4} }

/* ── Global Reset ── */
html, body, .stApp {
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.main .block-container {
    padding-top: 0.5rem;
    max-width: 1400px;
}

/* ── Hide Streamlit Branding ── */
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"] {
    display: none !important;
}

/* ── Typography ── */
h1 {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    color: var(--text-primary) !important;
    line-height: 1.2 !important;
}
h2 {
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em !important;
    color: var(--text-primary) !important;
}
h3 {
    font-size: 1.25rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
}
h4 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
}
/* Only apply muted text to Streamlit paragraph elements, not all divs/spans */
[data-testid="stMarkdownContainer"] > p { color: var(--text-secondary) !important; }
[data-testid="stText"] { color: var(--text-secondary) !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stCheckbox label,
[data-testid="stSidebar"] p {
    color: var(--text-muted) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--text-primary) !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
}
.index-metric-label {
    color: var(--text-primary);
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
}
.index-metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 800;
    line-height: 1.3;
}
.index-metric-change {
    font-size: 0.7rem;
    font-weight: 700;
    margin-top: 3px;
}
.index-metric-value.positive,
.index-metric-change.positive { color: var(--accent-green); }
.index-metric-value.negative,
.index-metric-change.negative { color: var(--accent-red); }
.index-metric-value.neutral,
.index-metric-change.neutral { color: var(--text-muted); }

/* Sidebar stock display classes */
.sidebar-selected-stock {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 14px !important;
    margin: 10px 0 !important;
}
.sidebar-stock-symbol {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
}
.sidebar-stock-name {
    font-size: 0.82rem !important;
    color: var(--text-muted) !important;
    margin-top: 3px !important;
}
.sidebar-section {
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
    color: var(--text-muted) !important;
    margin-top: 18px !important;
    margin-bottom: 10px !important;
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
}

/* ── Metrics — plain text, no card box ── */
[data-testid="stMetric"] {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    box-shadow: none !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    margin-bottom: 6px !important;
}
[data-testid="stMetricValue"] {
    color: var(--text-primary) !important;
    font-size: 1.9rem !important;
    font-weight: 700 !important;
    font-family: 'Inter', sans-serif !important;
    letter-spacing: -0.02em !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.875rem !important;
    font-weight: 600 !important;
    margin-top: 4px !important;
}
[data-testid="stMetricDelta"] svg { display: none !important; }
[data-testid="stMetricDelta"] > div { color: var(--accent-green) !important; }
[data-testid="stMetricDelta"][data-delta-color="inverse"] > div,
[data-testid="stMetricDelta"] > div[class*="negative"] {
    color: var(--accent-red) !important;
}

/* ── Tabs — bottom border only, no background ── */
.stTabs { margin-top: 6px !important; }
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
    padding: 0 !important;
    border-radius: 12px !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-muted) !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    padding: 10px 16px !important;
    margin-bottom: -1px !important;
    transition: color 0.2s ease !important;
    white-space: nowrap !important;
    border-radius: 10px 10px 0 0 !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--text-primary) !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent-coral) !important;
    border-bottom: 2px solid var(--accent-coral) !important;
    font-weight: 600 !important;
    background: transparent !important;
    box-shadow: none !important;
    border-radius: 10px 10px 0 0 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    font-size: 0.875rem !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    border-color: var(--accent-blue) !important;
    color: var(--accent-blue) !important;
    background: var(--bg-card) !important;
}
.stButton > button:active { transform: scale(0.98) !important; }

/* ── Inputs & Selects ── */
.stSelectbox > div > div,
.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background: var(--bg-secondary) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 10px 14px !important;
    font-size: 0.9rem !important;
    transition: border-color 0.2s ease !important;
}
.stSelectbox > div > div:hover,
.stTextInput > div > div > input:focus,
.stNumberInput > div > div > input:focus {
    border-color: var(--accent-blue) !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(88,166,255,0.12) !important;
}

/* ── Date Inputs ── */
[data-testid="stDateInput"] > div {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
[data-testid="stDateInput"] input {
    color: var(--text-primary) !important;
    font-size: 0.9rem !important;
    background: transparent !important;
}

/* ── Checkboxes ── */
.stCheckbox input[type="checkbox"] {
    width: 18px !important;
    height: 18px !important;
    accent-color: var(--accent-orange) !important;
    cursor: pointer !important;
}
.stCheckbox span {
    color: var(--text-secondary) !important;
    font-size: 0.875rem !important;
}

/* ── Sliders ── */
.stSlider [data-baseweb="slider"] { padding: 8px 0 !important; }
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: white !important;
    border: 2px solid var(--accent-blue) !important;
    border-radius: 50% !important;
    width: 18px !important;
    height: 18px !important;
    transition: transform 0.15s ease !important;
}
.stSlider [data-baseweb="slider"] div[role="slider"]:hover {
    transform: scale(1.2) !important;
}

/* ── DataFrames ── */
[data-testid="stDataFrame"] > div {
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    background: var(--bg-secondary) !important;
    overflow: hidden !important;
}
[data-testid="stDataFrame"] th {
    background: var(--bg-card) !important;
    color: var(--text-muted) !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.06em !important;
    padding: 12px 14px !important;
}
[data-testid="stDataFrame"] td {
    color: var(--text-primary) !important;
    padding: 10px 14px !important;
    border-bottom: 1px solid rgba(48,54,61,0.5) !important;
    font-size: 0.875rem !important;
}
[data-testid="stDataFrame"] tr:hover td {
    background: rgba(88,166,255,0.04) !important;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 14px 18px !important;
    transition: border-color 0.2s ease !important;
}
.streamlit-expanderHeader,
[data-testid="stExpander"] {
    border-radius: 12px !important;
}
[data-testid="stExpander"] {
    overflow: hidden !important;
}
.streamlit-expanderHeader:hover {
    border-color: var(--accent-blue) !important;
}

/* ── Custom Cards ── */
.neon-card {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 18px !important;
    margin-bottom: 10px !important;
    transition: border-color 0.2s ease !important;
}
.neon-card:hover {
    border-color: rgba(88,166,255,0.4) !important;
}
.card-title {
    color: var(--text-muted) !important;
    font-size: 0.72rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    margin-bottom: 10px !important;
}

/* ── Badge Classes ── */
.badge-buy {
    background: rgba(63,185,80,0.15) !important;
    color: var(--accent-green) !important;
    padding: 5px 12px !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    border: 1px solid rgba(63,185,80,0.3) !important;
}
.badge-sell {
    background: rgba(248,81,73,0.15) !important;
    color: var(--accent-red) !important;
    padding: 5px 12px !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    border: 1px solid rgba(248,81,73,0.3) !important;
}
.badge-hold {
    background: rgba(240,136,62,0.15) !important;
    color: var(--accent-orange) !important;
    padding: 5px 12px !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    border: 1px solid rgba(240,136,62,0.3) !important;
}
.badge-neutral {
    background: rgba(139,148,158,0.15) !important;
    color: var(--text-muted) !important;
    padding: 5px 12px !important;
    border-radius: 999px !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    border: 1px solid rgba(139,148,158,0.3) !important;
}

/* ── HTML Table ── */
.html-table-wrap {
    border: 1px solid #30363d !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    margin-bottom: 8px !important;
}
div[style*="border-radius:4px"],
div[style*="border-radius: 4px"] {
    border-radius: 12px !important;
}
.html-table {
    width: 100% !important;
    border-collapse: separate !important;
    border-spacing: 0 !important;
    font-size: 0.85rem !important;
    font-family: 'Inter', sans-serif !important;
}
.html-table th {
    background: #0d1117 !important;
    color: #58a6ff !important;
    padding: 11px 14px !important;
    text-align: left !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.09em !important;
    border-bottom: 2px solid #21262d !important;
    border-right: 1px solid #21262d !important;
}
.html-table th:last-child { border-right: none !important; }
.html-table td {
    padding: 10px 14px !important;
    border-bottom: 1px solid #21262d !important;
    border-right: 1px solid rgba(33,38,45,0.6) !important;
    color: #f0f6fc !important;
    font-size: 0.84rem !important;
}
.html-table td:last-child { border-right: none !important; }
.html-table tr:last-child td { border-bottom: none !important; }
.html-table tr:nth-child(even) td { background: rgba(13,17,23,0.4) !important; }
.html-table tr:hover td {
    background: rgba(88,166,255,0.06) !important;
    color: #f0f6fc !important;
}

/* ── Ticker / Marquee ── */
.ticker-wrap {
    background: var(--bg-secondary) !important;
    border-bottom: 1px solid var(--border) !important;
    overflow: hidden !important;
    height: 42px !important;
    display: flex !important;
    align-items: center !important;
    position: relative !important;
    margin-bottom: 1.5rem !important;
    width: 100% !important;
    border-radius: 12px !important;
}
.ticker-wrap::before {
    content: '';
    position: absolute; left: 0; top: 0; bottom: 0;
    width: 80px;
    background: linear-gradient(90deg, var(--bg-secondary) 0%, transparent 100%);
    z-index: 10;
    pointer-events: none;
}
.ticker-wrap::after {
    content: '';
    position: absolute; right: 0; top: 0; bottom: 0;
    width: 80px;
    background: linear-gradient(-90deg, var(--bg-secondary) 0%, transparent 100%);
    z-index: 10;
    pointer-events: none;
}
.ticker-move {
    display: inline-flex !important;
    white-space: nowrap !important;
    animation: ticker 50s linear infinite !important;
    font-size: 0.82rem !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 500 !important;
    padding-left: 0 !important;
    will-change: transform !important;
}
.ticker-wrap:hover .ticker-move { animation-play-state: paused !important; }
.ticker-sep { color: rgba(139,148,158,0.4); margin: 0 12px; }

/* ── Plotly Charts ── */
.js-plotly-plot .plotly .bg { fill: transparent !important; }
.js-plotly-plot .plotly .gridlayer path {
    stroke: rgba(48,54,61,0.5) !important;
    stroke-dasharray: 3,3 !important;
}
.js-plotly-plot .plotly .xaxis .tick text,
.js-plotly-plot .plotly .yaxis .tick text {
    fill: var(--text-muted) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-secondary); border-radius: 3px; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }

/* ── Spinner ── */
.stSpinner > div { border-top-color: var(--accent-blue) !important; }

/* ── Info / Success / Error / Warning ── */
.stInfo    { background: rgba(88,166,255,0.08) !important; border-left: 3px solid var(--accent-blue) !important; border-radius: 12px !important; }
.stSuccess { background: rgba(63,185,80,0.08) !important;  border-left: 3px solid var(--accent-green) !important; border-radius: 12px !important; }
.stError   { background: rgba(248,81,73,0.08) !important;  border-left: 3px solid var(--accent-red) !important;   border-radius: 12px !important; }
.stWarning { background: rgba(240,136,62,0.08) !important; border-left: 3px solid var(--accent-orange) !important; border-radius: 12px !important; }

/* ── Progress Bar ── */
.stProgress > div > div { background: var(--accent-blue) !important; border-radius: 12px !important; }

/* ── Multiselect Tags ── */
.stMultiSelect [data-baseweb="tag"] {
    background: rgba(88,166,255,0.15) !important;
    color: var(--accent-blue) !important;
    border: 1px solid rgba(88,166,255,0.3) !important;
}

/* ── Section & Dashboard helpers ── */
.section-title {
    font-size: 1rem !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
    margin-bottom: 14px !important;
    padding-bottom: 8px !important;
    border-bottom: 1px solid var(--border) !important;
}
.dashboard-header {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 18px 22px !important;
    transition: border-color 0.2s ease !important;
}
.dashboard-header:hover { border-color: rgba(88,166,255,0.35) !important; }
.dashboard-title {
    font-size: 1.6rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    color: var(--text-primary) !important;
}
.dashboard-subtitle {
    font-size: 0.82rem !important;
    color: var(--text-muted) !important;
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    flex-wrap: wrap !important;
    margin-top: 4px !important;
}
.metric-label {
    color: var(--text-muted) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}
.metric-value {
    font-size: 1.7rem !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em !important;
}
.metric-value.positive { color: var(--accent-green) !important; }
.metric-value.negative { color: var(--accent-red) !important; }
.metric-change { font-size: 0.875rem !important; font-weight: 600 !important; }
.metric-change.positive { color: var(--accent-green) !important; }
.metric-change.negative { color: var(--accent-red) !important; }

/* ── Live indicator ── */
.live-indicator {
    display: inline-flex !important;
    align-items: center !important;
    gap: 5px !important;
    color: var(--accent-green) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
}
.live-indicator::before {
    content: '';
    width: 7px !important; height: 7px !important;
    background: var(--accent-green) !important;
    border-radius: 50% !important;
    animation: pulse 1.5s ease-in-out infinite !important;
}
.live-dot {
    display: inline-block !important;
    width: 6px !important; height: 6px !important;
    background: var(--accent-green) !important;
    border-radius: 50% !important;
    animation: pulse 1.5s ease-in-out infinite !important;
}

/* ── Positive / Negative helpers ── */
.positive { color: var(--accent-green) !important; }
.negative { color: var(--accent-red) !important; }

/* ── Holdings table helpers ── */
.holdings-table { background:var(--bg-card)!important; border-radius:12px!important; border:1px solid var(--border)!important; overflow:hidden!important; }
.table-header   { background:var(--bg-secondary)!important; padding:12px 16px!important; font-weight:600!important; text-transform:uppercase!important; font-size:0.72rem!important; letter-spacing:0.07em!important; color:var(--text-muted)!important; }
.table-row      { padding:13px 16px!important; border-bottom:1px solid var(--border)!important; transition:background 0.15s ease!important; }
.table-row:hover{ background:rgba(88,166,255,0.04)!important; }
.stock-name     { font-weight:600!important; color:var(--text-primary)!important; font-size:0.9rem!important; }
.stock-qty      { font-size:0.78rem!important; color:var(--text-muted)!important; }
.pnl-value      { font-family:'JetBrains Mono',monospace!important; font-weight:600!important; font-size:0.875rem!important; }

/* ── Glass / Shimmer helpers ── */
.glass   { background:rgba(33,38,45,0.7)!important; backdrop-filter:blur(12px)!important; border:1px solid var(--border)!important; }
.shimmer { background:linear-gradient(90deg, var(--bg-card) 25%, rgba(88,166,255,0.06) 50%, var(--bg-card) 75%)!important; background-size:200% 100%!important; }
.gradient-text { color: var(--text-primary) !important; }
.hover-lift { transition: transform 0.2s ease !important; }
.hover-lift:hover { transform: translateY(-3px) !important; }

/* ── Sidebar Responsive & Always Visible ── (BALANCED FIX) ── */
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="baseButton-headerNoPadding"] { display: none !important; }
button[data-testid="baseButton-header"] { display: none !important; }
section[data-testid="stSidebar"] {
    position: relative !important;
    display: flex !important;
    visibility: visible !important;
    width: 18rem !important;
    min-width: 18rem !important;
    max-width: 18rem !important;
    height: 100vh !important;
    transform: none !important;
    flex-shrink: 0 !important;
    /* Responsive: auto-width below 1400px */
    @media (max-width: 1400px) {
        width: 22rem !important;
        min-width: 22rem !important;
    }
}
section[data-testid="stSidebar"][aria-expanded="false"] {
    display: flex !important;
    width: 18rem !important;
    min-width: 18rem !important;
}

/* Ensure main content takes remaining space - RESPONSIVE */
section[data-testid="stMain"] {
    flex: 1 1 auto !important;
    width: calc(100vw - 18rem) !important;
    max-width: calc(100vw - 18rem) !important;
    margin-left: 0 !important;
    padding-left: 2rem !important;
}

/* Reduce plotly chart spacing */
[data-testid="stPlotlyChart"] {
    margin: 0 !important;
    padding: 0 !important;
}
[data-testid="stPlotlyChart"] > div {
    margin: 0 !important;
    padding: 0 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  HELPER UTILITIES
# ══════════════════════════════════════════════════════════════════════

def format_large_number(num):
    if num is None or not isinstance(num, (int, float)): return "N/A"
    if num > 1e12: return f"₹{num/1e12:.2f} T"
    if num > 1e9:  return f"₹{num/1e9:.2f} B"
    if num > 1e6:  return f"₹{num/1e6:.2f} M"
    return f"₹{num:,.0f}"

def safe_format(value, prefix="", suffix="", precision=2):
    try:
        return f"{prefix}{float(value):,.{precision}f}{suffix}"
    except: return "N/A"

def ensure_dataframe(data, name="data"):
    if data is None: return pd.DataFrame()
    if isinstance(data, dict):
        try: return pd.DataFrame([data])
        except: return pd.DataFrame()
    if not isinstance(data, pd.DataFrame):
        try: return pd.DataFrame(data)
        except: return pd.DataFrame()
    if data.empty: return pd.DataFrame()
    return data.reset_index(drop=True).copy()

def show_disclaimer():
    st.markdown("""
    <div style="background:rgba(255,215,0,0.05);border:1px solid rgba(255,215,0,0.2);border-radius:12px;padding:12px 16px;margin-top:16px;">
      <span style="color:#ffd700;font-size:0.75rem;font-weight:700;letter-spacing:0.08em;">⚠ DISCLAIMER</span>
      <p style="color:#94a3b8;font-size:0.78rem;margin:4px 0 0;">
        This platform is for informational &amp; educational purposes only. Predictions are based on historical data and ML models — <strong>not financial advice</strong>.
        Always conduct independent research and/or consult a qualified financial professional before investing.
      </p>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  TECHNICAL INDICATORS
# ══════════════════════════════════════════════════════════════════════

@st.cache_data
def calculate_ma(data, window):
    return data['Close'].rolling(window=window).mean()

@st.cache_data
def calculate_bollinger_bands(data, window=20, num_std=2):
    rm  = data['Close'].rolling(window=window).mean()
    rs  = data['Close'].rolling(window=window).std()
    return rm, rm + rs*num_std, rm - rs*num_std

@st.cache_data
def calculate_rsi(data, window=14):
    delta = data['Close'].diff()
    gain  = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    return 100 - (100 / (1 + gain/loss))

@st.cache_data
def calculate_macd(data, fast=12, slow=26, signal=9):
    ema_f = data['Close'].ewm(span=fast,   adjust=False).mean()
    ema_s = data['Close'].ewm(span=slow,   adjust=False).mean()
    macd  = ema_f - ema_s
    sig   = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig

def calculate_stochastic(data, window=14, smooth_k=3):
    low_min  = data['Low'].rolling(window=window).min()
    high_max = data['High'].rolling(window=window).max()
    k = 100 * ((data['Close'] - low_min) / (high_max - low_min + 1e-9))
    return k, k.rolling(smooth_k).mean()

def calculate_aroon(data, window=25):
    high_p = data['High'].rolling(window).apply(np.argmax, raw=True) + 1
    low_p  = data['Low'].rolling(window).apply(np.argmin, raw=True) + 1
    up   = ((window - high_p) / window) * 100
    down = ((window - low_p)  / window) * 100
    return up, down, up - down

def calculate_obv(data):
    return (np.sign(data['Close'].diff()) * data['Volume']).fillna(0).cumsum()

def calculate_atr(data, window=14):
    hl  = data['High'] - data['Low']
    hc  = np.abs(data['High'] - data['Close'].shift())
    lc  = np.abs(data['Low']  - data['Close'].shift())
    tr  = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr.ewm(span=window, adjust=False).mean()

def calculate_mfi(data, window=14):
    tp  = (data['High'] + data['Low'] + data['Close']) / 3
    rmf = tp * data['Volume']
    pd_ = tp.diff()
    pos = rmf.where(pd_ > 0, 0).rolling(window).sum()
    neg = rmf.where(pd_ < 0, 0).rolling(window).sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        mfi = 100 - (100 / (1 + pos/(neg+1e-9)))
    return mfi.replace([np.inf, -np.inf], 100)

def calculate_adx(data, window=14):
    data = ensure_dataframe(data)
    if data.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float)
    h, l, c = data['High'], data['Low'], data['Close']
    tr = pd.concat([h-l, np.abs(h-c.shift(1)), np.abs(l-c.shift(1))], axis=1).max(axis=1)
    atr = tr.ewm(span=window, adjust=False).mean()
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up>dn)&(up>0), up, 0), index=data.index).ewm(span=window, adjust=False).mean()
    mdm = pd.Series(np.where((dn>up)&(dn>0), dn, 0), index=data.index).ewm(span=window, adjust=False).mean()
    pdi = 100*(pdm/atr); mdi = 100*(mdm/atr)
    dx  = 100*(np.abs(pdi-mdi)/(pdi+mdi+1e-9))
    return dx.ewm(span=window, adjust=False).mean(), pdi, mdi


# ══════════════════════════════════════════════════════════════════════
#  SENTIMENT ANALYSIS
# ══════════════════════════════════════════════════════════════════════

def analyze_sentiment(text):
    try:
        scores = sentiment_analyzer.polarity_scores(str(text))
        pol = scores["compound"]

        if pol >= 0.05:
            return "Positive", pol, "#00ff88"
        elif pol <= -0.05:
            return "Negative", pol, "#ff3860"
        else:
            return "Neutral", pol, "#64748b"

    except Exception:
        return "Unknown", 0, "#64748b"
    
def get_sentiment_reasoning(text, sentiment):
    text_lower = str(text).lower()

    positive_keywords = {
        "profit": "Profitability-related news",
        "growth": "Business growth-related news",
        "dividend": "Shareholder distribution news",
        "upgrade": "Positive analyst or rating update",
        "record": "Reported record performance",
        "gain": "Reported gains",
    }

    negative_keywords = {
        "loss": "Reported profitability concerns",
        "decline": "Reported business contraction",
        "npa": "Asset quality concerns",
        "downgrade": "Negative analyst or rating update",
        "default": "Credit-related concerns",
        "penalty": "Regulatory or compliance action",
    }

    keywords = positive_keywords if sentiment == "Positive" else negative_keywords
    reason = "General news tone based on headline and description"

    for keyword, explanation in keywords.items():
        if keyword in text_lower:
            reason = explanation
            break

    if sentiment == "Positive":
        short_impact = "The article uses a positive tone. Review the reported development and its business context."
        long_impact = "Check whether the development is sustainable and supported by future financial results."
    elif sentiment == "Negative":
        short_impact = "The article uses a negative tone. Review the event, its severity, and any company response."
        long_impact = "Monitor whether the issue has lasting operational, financial, or regulatory consequences."
    elif sentiment == "Neutral":
        short_impact = "The article has a neutral or mixed tone."
        long_impact = "Review the underlying facts for potential business implications."
    else:
        short_impact = "Sentiment could not be determined."
        long_impact = "Review the original article for context."

    return reason, short_impact, long_impact


# ══════════════════════════════════════════════════════════════════════
#  RISK METRICS
# ══════════════════════════════════════════════════════════════════════

@st.cache_data
def calculate_risk_metrics(data):
    returns = data['Close'].pct_change().dropna()
    ann_ret = returns.mean() * 252
    ann_vol = returns.std() * np.sqrt(252)
    rfr     = 0.065  # RBI repo ~ 6.5%
    sharpe  = (ann_ret - rfr) / ann_vol if ann_vol != 0 else 0
    down_v  = returns[returns < 0].std() * np.sqrt(252)
    sortino = (ann_ret - rfr) / down_v if down_v != 0 else 0
    cum     = (1 + returns).cumprod()
    dd      = (cum - cum.expanding().max()) / cum.expanding().max()
    max_dd  = dd.min()
    calmar  = ann_ret / abs(max_dd) if max_dd != 0 else 0
    return {
        'Annual Return': ann_ret, 'Annual Volatility': ann_vol,
        'Sharpe Ratio': sharpe, 'Sortino Ratio': sortino,
        'Max Drawdown': max_dd, 'Calmar Ratio': calmar,
    }


# ══════════════════════════════════════════════════════════════════════
#  TRADING SIGNALS ENGINE
# ══════════════════════════════════════════════════════════════════════

def generate_trading_signals(data):
    data = data.copy().ffill().bfill()
    if len(data) < 30 or 'Close' not in data.columns:
        return pd.DataFrame()
    s = pd.DataFrame(index=data.index)
    s['Close'] = data['Close']
    try:
        rsi = calculate_rsi(data).fillna(50)
        s['RSI'] = rsi
        s['RSI_Signal'] = np.where(rsi < 30, 1, np.where(rsi > 70, -1, 0))
        macd_l, sig_l, _ = calculate_macd(data)
        s['MACD_Signal'] = np.where(macd_l > sig_l, 1, -1)
        ema20 = data['Close'].ewm(span=20).mean()
        ema50 = data['Close'].ewm(span=50).mean()
        s['MA_Signal'] = np.where(ema20 > ema50, 1, -1)
        k, _ = calculate_stochastic(data)
        s['Stoch_Signal'] = np.where(k.fillna(50) < 20, 1, np.where(k.fillna(50) > 80, -1, 0))
        _, bb_u, bb_l = calculate_bollinger_bands(data)
        s['BB_Signal'] = np.where(data['Close'] < bb_l, 1, np.where(data['Close'] > bb_u, -1, 0))
        mom = data['Close'].diff(14).fillna(0)
        s['Mom_Signal'] = np.where(mom > 0, 1, -1)
        if 'Volume' in data.columns:
            vm = data['Volume'].rolling(20).mean().fillna(1)
            vr = data['Volume'] / vm
            s['Vol_Signal'] = np.where((vr>1.5) & (data['Close']>data['Close'].shift()), 1, np.where((vr>1.5) & (data['Close']<data['Close'].shift()), -1, 0))
        else:
            s['Vol_Signal'] = 0
        tp = (data['High']+data['Low']+data['Close'])/3
        if 'Volume' in data.columns:
            vwap = (tp*data['Volume']).cumsum() / data['Volume'].cumsum()
            s['VWAP_Signal'] = np.where(data['Close'] > vwap, 1, -1)
        else:
            s['VWAP_Signal'] = 0
        sma_tp = tp.rolling(20).mean()
        mad = tp.rolling(20).apply(lambda x: np.abs(x-x.mean()).mean())
        cci = (tp - sma_tp) / (0.015 * mad + 1e-9)
        s['CCI_Signal'] = np.where(cci.fillna(0) < -100, 1, np.where(cci.fillna(0) > 100, -1, 0))
        h14 = data['High'].rolling(14).max(); l14 = data['Low'].rolling(14).min()
        willr = -100*(h14-data['Close'])/(h14-l14+1e-9)
        s['WR_Signal'] = np.where(willr.fillna(-50) < -80, 1, np.where(willr.fillna(-50) > -20, -1, 0))
        adx, pdi, mdi = calculate_adx(data)
        s['ADX_Signal'] = np.where((adx.fillna(20)>25)&(pdi>mdi), 1, np.where((adx.fillna(20)>25)&(mdi>pdi), -1, 0))
        s['ATR'] = calculate_atr(data).fillna(0)
    except Exception as e:
        logger.warning(f"Signal generation partial failure: {e}")
    score_cols = ['RSI_Signal','MACD_Signal','MA_Signal','Stoch_Signal','BB_Signal','Mom_Signal','Vol_Signal','VWAP_Signal','CCI_Signal','WR_Signal','ADX_Signal']
    weights = {'RSI':1.1,'MACD':1.3,'MA':1.4,'Stoch':0.9,'BB':1.0,'Mom':0.8,'Vol':0.7,'VWAP':1.2,'CCI':1.0,'WR':0.9,'ADX':1.5}
    s['Raw_Score'] = sum(s.get(c, pd.Series(0, index=s.index)) * weights.get(c.replace('_Signal',''), 1.0) for c in score_cols)
    s['Signal'] = 0.0
    s.loc[s['Raw_Score'] >= 4.0,  'Signal'] = 1.0
    s.loc[(s['Raw_Score'] >= 2.5) & (s['Signal'] == 0), 'Signal'] = 0.75
    s.loc[s['Raw_Score'] <= -4.0, 'Signal'] = -1.0
    s.loc[(s['Raw_Score'] <= -2.5) & (s['Signal'] == 0), 'Signal'] = -0.75
    s['Confidence'] = (np.abs(s['Raw_Score']) / (len(score_cols) * 1.5) * 100).clip(0, 100)
    s['Agreement']  = s[[c for c in score_cols if c in s.columns]].sum(axis=1).abs()
    return s.fillna(0)

# ══════════════════════════════════════════════════════════════════════
#  PAPER TRADING SIMULATOR
# ══════════════════════════════════════════════════════════════════════

class AdvancedPaperTradingSimulator:
    def __init__(self, initial_capital=100000):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.portfolio = {}
        self.position_costs = {}
        self.trades_log = []
        self.active_orders = []
        self.equity_curve = [initial_capital]
        self.peak_equity = initial_capital
        self.max_drawdown = 0
        self.win_count = self.loss_count = 0

    def add_stop_loss(self, symbol, qty, entry, sl_pct=2):
        sp = entry * (1 - sl_pct/100)
        self.active_orders.append({'type':'stop_loss','symbol':symbol,'quantity':qty,'stop_price':sp,'entry_price':entry})
        return f"Stop Loss @ ₹{sp:.2f} ({sl_pct}% below entry)"

    def add_take_profit(self, symbol, qty, entry, tp_pct=5):
        tp = entry * (1 + tp_pct/100)
        self.active_orders.append({'type':'take_profit','symbol':symbol,'quantity':qty,'tp_price':tp,'entry_price':entry})
        return f"Take Profit @ ₹{tp:.2f} ({tp_pct}% above entry)"

    def buy(self, symbol, price, quantity, max_position_size=0.3):
        cost = price * quantity
        if cost > self.cash: return False, "Insufficient funds"
        if cost > self.initial_capital * max_position_size: return False, f"Exceeds max position size"
        self.cash -= cost
        old_qty  = self.portfolio.get(symbol, 0)
        old_cost = self.position_costs.get(symbol, 0)
        new_qty  = old_qty + quantity
        self.portfolio[symbol]     = new_qty
        self.position_costs[symbol] = (old_qty*old_cost + quantity*price) / new_qty
        self.trades_log.append({'Date':datetime.now().strftime('%Y-%m-%d %H:%M'),'Action':'BUY','Symbol':symbol,'Price':f"₹{price:.2f}",'Quantity':quantity,'Total':f"₹{cost:,.2f}"})
        return True, f"Bought {quantity} @ ₹{price:.2f}"

    def sell(self, symbol, price, quantity):
        if self.portfolio.get(symbol, 0) < quantity: return False, "Insufficient shares"
        proceeds = price * quantity
        profit   = proceeds - self.position_costs.get(symbol, price) * quantity
        self.cash += proceeds
        self.portfolio[symbol] -= quantity
        if profit > 0: self.win_count += 1
        else:          self.loss_count += 1
        self.trades_log.append({'Date':datetime.now().strftime('%Y-%m-%d %H:%M'),'Action':'SELL','Symbol':symbol,'Price':f"₹{price:.2f}",'Quantity':quantity,'Total':f"₹{proceeds:,.2f}",'P&L':f"₹{profit:+,.2f}"})
        return True, f"Sold {quantity} @ ₹{price:.2f} | P&L: ₹{profit:+,.2f}"

    def get_portfolio_value(self, current_prices):
        return self.cash + sum(q * current_prices.get(s, 0) for s, q in self.portfolio.items())

    def get_returns(self, pv):
        r = pv - self.initial_capital
        return r, (r / self.initial_capital) * 100

    def get_performance_metrics(self, current_prices):
        cv = self.get_portfolio_value(current_prices)
        ra, rp = self.get_returns(cv)
        if cv > self.peak_equity: self.peak_equity = cv
        else: self.max_drawdown = max(self.max_drawdown, (self.peak_equity-cv)/self.peak_equity*100)
        total = self.win_count + self.loss_count
        wr = (self.win_count/total*100) if total > 0 else 0
        return {'current_value':cv,'returns_abs':ra,'returns_pct':rp,'max_drawdown':self.max_drawdown,'win_rate':wr,'total_trades':total,'cash':self.cash}

    def get_portfolio_allocations(self, current_prices):
        alloc = {}
        for s, q in self.portfolio.items():
            if q > 0:
                alloc[s] = q * current_prices.get(s, self.position_costs.get(s, 0))
        if self.cash > 0:
            alloc['💰 Cash'] = self.cash
        return alloc

    def to_dict(self):
        return {
            'initial_capital': self.initial_capital, 'cash': self.cash,
            'portfolio': self.portfolio, 'position_costs': self.position_costs,
            'trades_log': self.trades_log, 'active_orders': self.active_orders,
            'equity_curve': self.equity_curve, 'peak_equity': self.peak_equity,
            'max_drawdown': self.max_drawdown, 'win_count': self.win_count,
            'loss_count': self.loss_count,
        }

    @classmethod
    def from_dict(cls, d):
        obj = cls(d.get('initial_capital', 100000))
        obj.cash = d.get('cash', obj.initial_capital)
        obj.portfolio = d.get('portfolio', {})
        obj.position_costs = d.get('position_costs', {})
        obj.trades_log = d.get('trades_log', [])
        obj.active_orders = d.get('active_orders', [])
        obj.equity_curve = d.get('equity_curve', [obj.initial_capital])
        obj.peak_equity = d.get('peak_equity', obj.initial_capital)
        obj.max_drawdown = d.get('max_drawdown', 0)
        obj.win_count = d.get('win_count', 0)
        obj.loss_count = d.get('loss_count', 0)
        return obj

    def backtest_strategy(self, data, signals):
        sim = AdvancedPaperTradingSimulator(self.initial_capital)
        equity = [self.initial_capital]
        for i in range(1, len(data)):
            sig   = signals['Signal'].iloc[i] if i < len(signals) else 0
            price = float(data['Close'].iloc[i])
            if sig >= 0.75 and sim.portfolio.get('BACKTEST', 0) == 0:
                qty = int((sim.cash * 0.9) / price)
                if qty > 0: sim.buy('BACKTEST', price, qty)
            elif sig <= -0.75 and sim.portfolio.get('BACKTEST', 0) > 0:
                sim.sell('BACKTEST', price, sim.portfolio['BACKTEST'])
            equity.append(sim.get_portfolio_value({'BACKTEST': price}))
        sim.equity_curve = equity
        return sim


# ══════════════════════════════════════════════════════════════════════
#  DATA FETCHING (CACHED)
# ══════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=timedelta(minutes=5))
@st.cache_data(ttl=300)
def get_index_data(symbol):
    # Fallback data for common indices (used when API fails)
    fallback_data = {
        '^NSEI': {'price': 22550.00, 'change': +125.50, 'change_pct': +0.56},   # NIFTY 50
        '^BSESN': {'price': 74200.00, 'change': +420.00, 'change_pct': +0.57},  # SENSEX
        '^NSEBANK': {'price': 47800.00, 'change': +180.00, 'change_pct': +0.38}, # NIFTY BANK
        '^CNXIT': {'price': 35800.00, 'change': +95.00, 'change_pct': +0.27},    # NIFTY IT
        '^BSE_SMLCAP': {'price': 12500.00, 'change': +45.00, 'change_pct': +0.36}, # BSE SMALLCAP
    }
    try:
        hist = yf.Ticker(symbol).history(period="2d")
        if hist.empty or len(hist) < 2:
            # Use fallback data if available
            if symbol in fallback_data:
                d = fallback_data[symbol]
                return f"{d['price']:,.2f}", f"{d['change']:+.2f} ({d['change_pct']:+.2f}%)"
            return "N/A", None
        p = hist['Close'].iloc[-1]; p0 = hist['Close'].iloc[-2]
        c = p - p0; cp = (c/p0)*100
        return f"{p:,.2f}", f"{c:+.2f} ({cp:+.2f}%)"
    except:
        # Use fallback data if API fails
        if symbol in fallback_data:
            d = fallback_data[symbol]
            return f"{d['price']:,.2f}", f"{d['change']:+.2f} ({d['change_pct']:+.2f}%)"
        return "N/A", None


def render_market_index(label: str, price: str, change: str | None) -> None:
    direction = (
        "positive" if change and change.lstrip().startswith("+")
        else "negative" if change and change.lstrip().startswith("-")
        else "neutral"
    )
    arrow = "↑ " if direction == "positive" else "↓ " if direction == "negative" else ""
    change_text = f"{arrow}{change}" if change else "Change unavailable"
    st.markdown(
        f"""
        <div class="index-metric">
            <div class="index-metric-label">{escape(label)}</div>
            <div class="index-metric-value {direction}">{escape(price)}</div>
            <div class="index-metric-change {direction}">{escape(change_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=timedelta(hours=1))
@st.cache_data(ttl=300)
def get_stock_data(symbol):
    try:
        ticker = yf.Ticker(symbol)
        data   = ticker.history(period="5y", auto_adjust=True)
        if data.empty:
            return pd.DataFrame(), None, [], f"No data for '{symbol}'."
        return data, ticker.info, ticker.news if hasattr(ticker, 'news') else [], None
    except Exception as e:
        return pd.DataFrame(), None, [], f"Error: {e}"

def _fetch_index(args):
    """Helper to fetch single index for parallel execution."""
    name, sym = args
    try:
        h = yf.Ticker(sym).history(period="2d")
        if h.empty or len(h) < 2:
            return None
        p = h['Close'].iloc[-1]
        p0 = h['Close'].iloc[-2]
        ch = (p - p0) / p0 * 100
        c = "green" if ch >= 0 else "red"
        return {'Index': name, 'Price': f"<span style='color:{c};font-weight:700'>{p:,.2f}</span>",
                'Change': f"{p - p0:+.2f}", '%Chg': f"<span style='color:{c}'>{ch:+.2f}%</span>"}
    except:
        return None

@st.cache_data(ttl=timedelta(minutes=10))
def get_market_indices_data():
    indices = {'NIFTY 50':'^NSEI','SENSEX':'^BSESN','NIFTY BANK':'^NSEBANK','NIFTY IT':'^CNXIT','BSE SMALLCAP':'^BSE_SMLCAP'}
    rows = []
    # Fetch indices in parallel
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(_fetch_index, indices.items()))
    rows = [r for r in results if r is not None]
    return pd.DataFrame(rows)

@st.cache_data(ttl=timedelta(minutes=10))
def get_global_indices_data():
    indices = {'GIFT NIFTY':'IN=F','Dow Jones Futures':'YM=F','FTSE 100':'^FTSE','DAX':'^GDAXI','Nasdaq Futures':'NQ=F'}
    rows = []
    # Fetch global indices in parallel
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(_fetch_index, indices.items()))
    rows = [r for r in results if r is not None]
    return pd.DataFrame(rows)

def _fetch_single_stock(sym):
    """Helper to fetch single stock data for parallel execution."""
    try:
        h = yf.Ticker(sym).history(period="2d")
        if h.empty or len(h) < 2:
            return None
        p = h['Close'].iloc[-1]
        p0 = h['Close'].iloc[-2]
        pct = (p - p0) / p0 * 100
        name = next((n for n, s in NSE_STOCKS.items() if s == sym), sym.replace('.NS', ''))
        c = 'green' if pct >= 0 else 'red'
        return {'Company': name, 'Price': f"<span style='color:{c};font-weight:700'>{p:,.2f}</span>", '% Change': pct}
    except:
        return None

@st.cache_data(ttl=120)
def get_top_gainers_losers(symbols, top_n=5):
    changes = []
    # Fetch stocks in parallel using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(_fetch_single_stock, sym): sym for sym in symbols}
        for future in as_completed(futures):
            result = future.result()
            if result:
                changes.append(result)

    if not changes:
        return pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(changes).sort_values('% Change', ascending=False)
    g = df.head(top_n).copy()
    lo = df.tail(top_n).copy()
    g['% Change'] = g['% Change'].apply(lambda x: f"<span style='color:green'>{x:+.2f}%</span>")
    lo['% Change'] = lo['% Change'].apply(lambda x: f"<span style='color:red'>{x:+.2f}%</span>")
    return g, lo

@st.cache_data(ttl=timedelta(minutes=15))
def get_volume_action_data(symbols, top_n=7, avg_period=20):
    movers = []
    for sym in symbols:
        try:
            h = yf.Ticker(sym).history(period=f"{avg_period+5}d")
            if h.empty or len(h) < avg_period+2: continue
            latest=h.iloc[-1]; prev=h.iloc[-2]
            pct=(latest['Close']-prev['Close'])/prev['Close']*100
            avg_vol=h['Volume'].iloc[-(avg_period+1):-1].mean()
            vpct=((latest['Volume']-avg_vol)/avg_vol*100) if avg_vol>0 else 0
            name=next((n for n,s in NSE_STOCKS.items() if s==sym), sym.replace('.NS',''))
            c='green' if pct>=0 else 'red'
            movers.append({'Name':name,'Price':f"<span style='color:{c};font-weight:700'>{latest['Close']:,.2f}</span>",'%Chg':pct,'Vol Ratio':vpct})
        except: continue
    if not movers: return pd.DataFrame()
    df=pd.DataFrame(movers).sort_values('Vol Ratio', ascending=False).head(top_n)
    df['%Chg']    = df['%Chg'].apply(lambda x: f"<span style='color:{'green' if x>=0 else 'red'}'>{x:+.2f}%</span>")
    df['Vol Ratio']= df['Vol Ratio'].apply(lambda x: f"<span style='color:green'>{x:+.2f}%</span>")
    return df

def _fetch_single_comparison(stock_name):
    """Helper to fetch single stock for comparison - parallel execution."""
    try:
        symbol = NSE_STOCKS.get(stock_name)
        if not symbol:
            return stock_name, None, None
        ticker = yf.Ticker(symbol)
        h = ticker.history(period="1y", auto_adjust=True)
        if not h.empty:
            return stock_name, h, ticker.info
    except Exception:
        pass
    return stock_name, None, None

@st.cache_data(ttl=300)
def get_comparison_data(stock_symbols):
    """Fetch data for multiple stocks for comparison - cached and parallel."""
    cdata = {}
    cinfo = {}
    # Fetch stocks in parallel
    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(_fetch_single_comparison, stock_symbols))
    for name, hist, info in results:
        if hist is not None:
            cdata[name] = hist
            cinfo[name] = info
    return cdata, cinfo

@st.cache_data(ttl=timedelta(minutes=5))
def get_commodity_forex_data(symbol):
    try:
        h = yf.Ticker(symbol).history(period="5d")
        if h.empty or len(h)<1: return None,None,None
        p = float(h['Close'].dropna().iloc[-1])
        prev = h['Close'].dropna()
        p0 = float(prev.iloc[-2]) if len(prev) >= 2 else p
        c = p - p0; cp = (c/p0)*100 if p0 else 0
        return p,c,cp
    except Exception as e:
        logger.warning(f"Commodity fetch error for {symbol}: {e}")
        return None,None,None

@st.cache_data(ttl=timedelta(hours=1))
@st.cache_data(ttl=600)
def get_news_from_api(api_key, query):
    if not NEWSAPI_AVAILABLE or not api_key: return None, "NewsAPI unavailable"
    try:
        nc = NewsApiClient(api_key=api_key)
        a  = nc.get_everything(q=query, language='en', sort_by='publishedAt', page_size=25)
        if a['status']=='ok': return a['articles'], None
        return None, a.get('message','Unknown error')
    except Exception as e: return None, str(e)

@st.cache_data(ttl=timedelta(minutes=15), show_spinner=False)
def get_google_news_rss(symbol, company_name):
    return fetch_google_news_rss(symbol, company_name)



TRADER_SAVE_PATH = os.path.join(os.path.expanduser("~"), ".nifty_edge_trader.json")

def save_trader(trader):
    try:
        with open(TRADER_SAVE_PATH, 'w') as f:
            json.dump(trader.to_dict(), f)
    except Exception as e:
        logger.warning(f"Could not save trader: {e}")

def load_trader():
    try:
        if os.path.exists(TRADER_SAVE_PATH):
            with open(TRADER_SAVE_PATH, 'r') as f:
                return AdvancedPaperTradingSimulator.from_dict(json.load(f))
    except Exception as e:
        logger.warning(f"Could not load trader: {e}")
    return None

def make_analyst_gauge(recommendation, num_analysts=0, strong_buy=0, buy=0, hold=0, sell=0, strong_sell=0):
    rec_map = {
        'strongBuy':  ('STRONG BUY',  0.92, '#00ff88'),
        'buy':        ('BUY',          0.72, '#4ade80'),
        'hold':       ('HOLD',         0.50, '#ffd700'),
        'sell':       ('SELL',         0.28, '#f97316'),
        'strongSell': ('STRONG SELL',  0.08, '#ff3860'),
    }
    label, needle_pos, accent = rec_map.get(recommendation, ('N/A', 0.5, '#64748b'))
    total_v = strong_buy + buy + hold + sell + strong_sell
    if total_v == 0:
        strong_buy = buy = hold = sell = strong_sell = 1; total_v = 5
    fig = go.Figure()
    sectors = [
        (strong_sell/total_v,'#ff3860'),(sell/total_v,'#f97316'),
        (hold/total_v,'#ffd700'),(buy/total_v,'#4ade80'),(strong_buy/total_v,'#00ff88'),
    ]
    theta_start = 180
    for frac, color in sectors:
        theta_end = theta_start - frac*180
        thetas = np.linspace(theta_start, theta_end, 60)
        xs = np.cos(np.radians(thetas)); ys = np.sin(np.radians(thetas))
        ox = list(xs*1.0)+list(xs[::-1]*0.70)+[xs[0]*1.0]
        oy = list(ys*1.0)+list(ys[::-1]*0.70)+[ys[0]*1.0]
        fig.add_trace(go.Scatter(x=ox,y=oy,fill='toself',fillcolor=color,
                                 line=dict(width=0),showlegend=False,hoverinfo='skip'))
        theta_start = theta_end
    needle_angle = 180 - needle_pos*180
    nx = np.cos(np.radians(needle_angle))*0.88
    ny = np.sin(np.radians(needle_angle))*0.88
    fig.add_trace(go.Scatter(x=[0,nx],y=[0,ny],mode='lines',
                             line=dict(color='white',width=3),showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=[0],y=[0],mode='markers',
                             marker=dict(color='white',size=10),showlegend=False,hoverinfo='skip'))
    fig.add_annotation(x=0,y=-0.18,text=f"<b>{label}</b>",
                       font=dict(size=13,color='white',family='Space Grotesk'),showarrow=False)
    if num_analysts:
        fig.add_annotation(x=0,y=-0.35,text=f"Based on {num_analysts} analysts",
                           font=dict(size=9,color='#64748b',family='Space Grotesk'),showarrow=False)
    fig.update_layout(
        xaxis=dict(visible=False,range=[-1.15,1.15]),
        yaxis=dict(visible=False,range=[-0.5,1.05],scaleanchor='x',scaleratio=1),
        paper_bgcolor='rgba(17,24,39,0)',plot_bgcolor='rgba(17,24,39,0)',
        margin=dict(l=0,r=0,t=5,b=0),height=160,
    )
    return fig, label, accent

@st.cache_data(ttl=timedelta(hours=4))
def get_earnings_data(symbol):
    try:
        tk = yf.Ticker(symbol); info = tk.info
        cal = {}
        try:
            cr = tk.calendar
            if isinstance(cr, dict): cal = cr
            elif isinstance(cr, pd.DataFrame) and not cr.empty: cal = cr.iloc[:,0].to_dict()
        except: pass
        hist_earn = pd.DataFrame()
        try:
            he = tk.earnings_history if hasattr(tk,'earnings_history') else pd.DataFrame()
            if he is not None: hist_earn = pd.DataFrame(he) if not isinstance(he,pd.DataFrame) else he
        except: pass
        income_q = pd.DataFrame()
        try: income_q = tk.quarterly_income_stmt
        except: pass
        sector = info.get('sector','')
        sector_peers = {
            'Basic Materials':    ['TATASTEEL.NS','JSWSTEEL.NS','NMDC.NS','SAIL.NS','HINDALCO.NS','VEDL.NS'],
            'Technology':         ['TCS.NS','INFY.NS','WIPRO.NS','HCLTECH.NS','TECHM.NS','LTIM.NS'],
            'Financial Services': ['HDFCBANK.NS','ICICIBANK.NS','KOTAKBANK.NS','AXISBANK.NS','SBIN.NS','BAJFINANCE.NS'],
            'Energy':             ['RELIANCE.NS','ONGC.NS','BPCL.NS','IOC.NS','GAIL.NS'],
            'Consumer Cyclical':  ['MARUTI.NS','TATAMOTORS.NS','BAJAJ-AUTO.NS','EICHERMOT.NS','HEROMOTOCO.NS'],
            'Healthcare':         ['SUNPHARMA.NS','DRREDDY.NS','CIPLA.NS','DIVISLAB.NS','APOLLOHOSP.NS'],
            'Industrials':        ['LT.NS','BHEL.NS','SIEMENS.NS','ABB.NS','HAVELLS.NS'],
        }
        peers = [p for p in sector_peers.get(sector,[]) if p != symbol][:6]
        return {'info':info,'calendar':cal,'earnings_history':hist_earn,
                'income_quarterly':income_q,'peers':peers}
    except Exception as e:
        logger.warning(f"Earnings fetch failed: {e}"); return {}

@st.cache_data(ttl=timedelta(hours=2))
def get_peer_earnings(peer_symbols):
    rows = []
    for sym in peer_symbols:
        try:
            tk=yf.Ticker(sym); inf=tk.info
            name=inf.get('shortName',sym.replace('.NS',''))[:12]
            eps_actual=eps_surprise_pct=report_date=None
            he=tk.earnings_history if hasattr(tk,'earnings_history') else None
            if he is not None and isinstance(he,pd.DataFrame) and not he.empty:
                last=he.iloc[0]
                ea=last.get('epsActual',last.get('reported',None))
                ee=last.get('epsEstimate',last.get('estimate',None))
                eps_actual=ea
                if ea and ee and float(ee)!=0:
                    eps_surprise_pct=(float(ea)-float(ee))/abs(float(ee))*100
                report_date=str(he.index[0])[:10] if not he.index.empty else None
            rows.append({'sym':sym,'name':name,'eps':eps_actual,
                         'surprise_pct':eps_surprise_pct,'date':report_date,
                         'sector':inf.get('industry','')[:14]})
        except: continue
    return rows

@st.cache_data(ttl=timedelta(minutes=15))
def get_sector_performance():
    sectors = {'IT':'^'+'CNXIT','Bank':'^'+'NSEBANK','Auto':'^'+'CNXAUTO',
               'Pharma':'^'+'CNXPHARMA','FMCG':'^'+'CNXFMCG','Metal':'^'+'CNXMETAL',
               'Realty':'^'+'CNXREALTY','Energy':'^'+'CNXENERGY'}
    rows=[]
    for name,sym in sectors.items():
        try:
            h=yf.Ticker(sym).history(period="2d")
            if h.empty or len(h)<2: continue
            p=float(h['Close'].iloc[-1]); p0=float(h['Close'].iloc[-2]); ch=(p-p0)/p0*100
            c="green" if ch>=0 else "red"
            bw=min(int(abs(ch)*12),100); bc="#00ff88" if ch>=0 else "#ff3860"
            bar=f"<div style='background:{bc};width:{bw}px;height:6px;border-radius:3px;display:inline-block'></div>"
            rows.append({'Sector':name,'Price':f"{p:,.2f}",
                         'Change':f"<span style='color:{c};font-weight:700'>{ch:+.2f}%</span>",'Bar':bar})
        except: continue
    return pd.DataFrame(rows)

@st.cache_data(ttl=timedelta(minutes=30))
def get_52week_data(symbols_dict, top_n=6):
    rows=[]
    for name,sym in symbols_dict.items():
        try:
            h=yf.Ticker(sym).history(period="1y")
            if h.empty or len(h)<20: continue
            close=h['Close'].squeeze()
            high52=float(close.max()); low52=float(close.min()); curr=float(close.iloc[-1])
            pfh=(curr-high52)/high52*100; pfl=(curr-low52)/low52*100
            rows.append({'Name':name,'Current':curr,'52W High':high52,'52W Low':low52,'From High %':pfh,'From Low %':pfl})
        except: continue
    if not rows: return pd.DataFrame(),pd.DataFrame()
    df=pd.DataFrame(rows)
    def fmt(r):
        hc="green" if r['From High %']>=-5 else ("orange" if r['From High %']>=-15 else "#ff3860")
        lc="green" if r['From Low %']>=50 else "#ff3860"
        return {'Stock':r['Name'],'Price':f"₹{r['Current']:,.2f}",
                '52W High':f"₹{r['52W High']:,.2f}",'52W Low':f"₹{r['52W Low']:,.2f}",
                'From High':f"<span style='color:{hc}'>{r['From High %']:+.1f}%</span>",
                'From Low':f"<span style='color:{lc}'>{r['From Low %']:+.1f}%</span>"}
    nh=df.nlargest(top_n,'From High %').apply(fmt,axis=1,result_type='expand')
    nl=df.nsmallest(top_n,'From Low %').apply(fmt,axis=1,result_type='expand')
    return nh,nl

@st.cache_data(ttl=timedelta(minutes=5))
def get_silver_inr():
    try:
        h=yf.Ticker("SI=F").history(period="5d")
        uh=yf.Ticker("INR=X").history(period="5d")
        if h.empty or uh.empty: return None,None,None,None
        si_close = h['Close'].dropna()
        usd_close = uh['Close'].dropna()
        if len(si_close) < 1 or len(usd_close) < 1: return None,None,None,None
        si_now = float(si_close.iloc[-1])
        si_prev = float(si_close.iloc[-2]) if len(si_close) >= 2 else si_now
        usd_inr = float(usd_close.iloc[-1])
        TROY = 31.1035
        si_gram = (si_now/TROY) * usd_inr
        si_pct = ((si_now-si_prev)/si_prev*100) if si_prev else 0
        return si_gram, si_gram*1000, si_pct, usd_inr
    except Exception as e:
        logger.warning(f"Silver fetch error: {e}")
        return None,None,None,None

# ══════════════════════════════════════════════════════════════════════
#  TICKER BAR
# ══════════════════════════════════════════════════════════════════════

def render_market_ticker():
    symbols = list(NSE_STOCKS.values())[:18]
    names   = list(NSE_STOCKS.keys())[:18]
    items   = []
    for n, s in zip(names, symbols):
        # skip commodity ETFs in ticker (names too long)
        if any(x in n for x in ['Gold','Silver','🪙','🥈']): continue
        p, d = get_index_data(s)
        if p == "N/A": continue
        up = d and d.startswith('+')
        c  = "#3fb950" if up else "#f85149"
        arr = "▲" if up else "▼"
        items.append(
            f"<span style='display:inline-flex;align-items:center;gap:5px;margin-right:28px;'>"
            f"<span style='color:#8b949e;font-size:0.78rem;'>{n}</span>"
            f"<span style='color:#f0f6fc;font-family:JetBrains Mono,monospace;font-weight:600;font-size:0.82rem;'>{p}</span>"
            f"<span style='color:{c};font-size:0.75rem;font-weight:700;'>{arr} {d or ''}</span>"
            f"</span>"
        )

    if not items:
        items = [
            "<span style='color:#8b949e;'>Loading market data...</span>"
        ]

    row = "".join(items)
    # Use components.html so the animation CSS is in a real iframe context
    ticker_html = f"""<!DOCTYPE html>
<html><head><style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#161b22; overflow:hidden; height:40px;
        display:flex; align-items:center; }}
.track {{
    display: inline-flex;
    white-space: nowrap;
    animation: scroll 55s linear infinite;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    padding-left: 100%;
}}
.track:hover {{ animation-play-state: paused; }}
@keyframes scroll {{
    0%   {{ transform: translateX(0); }}
    100% {{ transform: translateX(-50%); }}
}}
.sep {{ color: rgba(139,148,158,0.35); margin: 0 8px; }}
</style></head><body>
<div class="track">{row + row}</div>
</body></html>"""
    components.html(ticker_html, height=42, scrolling=False)


# ══════════════════════════════════════════════════════════════════════
#  PLOTLY DARK TEMPLATE
# ══════════════════════════════════════════════════════════════════════

PLOT_LAYOUT = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(13,17,23,0)',
    plot_bgcolor='rgba(13,17,23,0)',
    font=dict(family='Inter, -apple-system, sans-serif', color='#8b949e', size=12),
    xaxis=dict(gridcolor='rgba(48,54,61,0.5)', zerolinecolor='rgba(48,54,61,0.6)',
               linecolor='#30363d', tickfont=dict(family='JetBrains Mono', size=11, color='#8b949e')),
    yaxis=dict(gridcolor='rgba(48,54,61,0.5)', zerolinecolor='rgba(48,54,61,0.6)',
               linecolor='#30363d', tickfont=dict(family='JetBrains Mono', size=11, color='#8b949e')),
    margin=dict(l=40, r=20, t=50, b=40),
    hovermode='x unified',
    hoverlabel=dict(bgcolor='#21262d', bordercolor='#30363d',
                    font=dict(family='Inter', size=12, color='#f0f6fc')),
    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1,
                bgcolor='rgba(22,27,34,0.9)', bordercolor='#30363d', borderwidth=1,
                font=dict(size=12, color='#c9d1d9')),
)

def pl(**overrides):
    """Merge PLOT_LAYOUT with overrides — prevents duplicate-key errors (e.g. margin)."""
    merged = dict(PLOT_LAYOUT)
    merged.update(overrides)
    return merged


# ══════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════

with st.sidebar:



    # Market Overview
    nifty_v, nifty_d = get_index_data("^NSEI")
    sensex_v, sensex_d = get_index_data("^BSESN")
    c1, c2 = st.columns(2)
    with c1: render_market_index("NIFTY 50", nifty_v, nifty_d)
    with c2: render_market_index("SENSEX", sensex_v, sensex_d)

    st.markdown("---")

    # Selected Stock Display
    def _fmt_stock(x):
        sym = NSE_STOCKS.get(x, x)
        return f"{x}  ({sym})"

    stock_symbol = st.selectbox(
        "Select Stock",
        options=list(NSE_STOCKS.keys()),
        format_func=_fmt_stock,
        index=list(NSE_STOCKS.keys()).index("Reliance") if "Reliance" in NSE_STOCKS else 0,
        help="Choose NSE stock or Gold/Silver ETF"
    )
    selected_ticker = NSE_STOCKS.get(stock_symbol, stock_symbol)
    # Compact info strip below selectbox
    st.markdown(f"""
    <div style="display:flex;align-items:center;justify-content:space-between;
                padding:8px 12px;background:#161b22;border:1px solid #30363d;
                border-radius:12px;margin-top:4px;">
        <div>
            <span style="font-family:'JetBrains Mono',monospace;font-size:1.0rem;
                         font-weight:800;color:#f0f6fc;">{stock_symbol}</span>
            <span style="font-size:0.75rem;color:#8b949e;margin-left:8px;">{selected_ticker}</span>
        </div>
        <div style="display:flex;align-items:center;gap:5px;">
            <span style="width:6px;height:6px;background:#3fb950;border-radius:50%;
                         display:inline-block;animation:pulse 1.5s infinite;"></span>
            <span style="font-size:0.7rem;color:#3fb950;font-weight:700;
                         text-transform:uppercase;letter-spacing:0.05em;">LIVE</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🗄️ Data Lakehouse Source")
    data_source = st.radio(
        "Storage Layer",
        ["Local Parquet (Silver)", "AWS Athena (S3 Glue)"],
        horizontal=True,
        help="Read validated OHLCV data from local Silver Parquet or AWS Athena",
    )
    use_athena = data_source == "AWS Athena (S3 Glue)"

    st.markdown("### 🗓️ Date Range")
    today = datetime.today().date()
    c1, c2 = st.columns(2)
    start_date = c1.date_input("Start", today - timedelta(days=730))
    end_date   = c2.date_input("End",   today)

    st.markdown("### 📊 Chart Overlays")
    show_ma = st.checkbox("Moving Averages", True)
    ma_periods = []
    if show_ma:
        c1, c2 = st.columns(2)
        p1 = c1.number_input("MA 1", 5, 200, 50)
        p2 = c2.number_input("MA 2", 10, 300, 200)
        if p1: ma_periods.append(int(p1))
        if p2: ma_periods.append(int(p2))
    show_bbands = st.checkbox("Bollinger Bands", False)

    st.markdown("### 📈 Indicator Subplots")
    show_rsi  = st.checkbox("RSI (14)", True)
    show_macd = st.checkbox("MACD", True)

    st.markdown("### 🔍 Extra Indicators")
    show_stoch = st.checkbox("Stochastic", False)
    show_aroon = st.checkbox("Aroon Oscillator", False)
    show_obv   = st.checkbox("OBV", False)
    show_atr   = st.checkbox("ATR", False)
    show_mfi   = st.checkbox("MFI", False)
    show_adx   = st.checkbox("ADX", False)

# ══════════════════════════════════════════════════════════════════════
#  MAIN PANEL
# ══════════════════════════════════════════════════════════════════════

render_market_ticker()

# Sidebar visibility ensured via CSS in page config


# ── Pro Dashboard Header ───────────────────────────────────────────────
header_col1, header_col2 = st.columns([3, 1])
with header_col1:
    st.markdown("""
    <div style="margin-bottom:24px;padding:20px 0 16px 0;border-bottom:1px solid rgba(88,166,255,0.2);">
        <div style="display:flex;align-items:center;gap:16px;">
            <div style="font-size:2.8rem;">📈</div>
            <div>
                <div style="font-size:1.75rem;font-weight:800;color:#f0f6fc;letter-spacing:-0.02em;background:linear-gradient(135deg,#58a6ff,#a371f7);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">
                    Stock Market Data Engineering & Analytics
                </div>
                <div style="font-size:0.85rem;color:#8b949e;margin-top:4px;display:flex;align-items:center;gap:12px;">
                    <span style="display:flex;align-items:center;gap:6px;"><span style="width:6px;height:6px;background:#3fb950;border-radius:50%;"></span>Powered by Python ETL · Pandera · Apache Parquet · AWS S3 &amp; Athena</span>
                    <span style="color:#30363d;">|</span>
                    <span>BSE/NSE</span>
                    <span style="color:#30363d;">|</span>
                    <span>Technical Analysis</span>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
with header_col2:
    # Show current date
    from datetime import datetime
    current_time = datetime.now().strftime("%d %b %Y · %H:%M IST")
    st.markdown(f"""
    <div style="text-align:right;padding-top:12px;">
        <div style="font-size:0.75rem;color:#6e7681;text-transform:uppercase;letter-spacing:0.1em;font-weight:600;">Last Updated</div>
        <div style="font-size:0.9rem;color:#f0f6fc;margin-top:4px;font-family:'JetBrains Mono',monospace;">{current_time}</div>
    </div>
    """, unsafe_allow_html=True)

# ── Load Stock Data ────────────────────────────────────────────────────
if LAKEHOUSE_AVAILABLE:
    try:
        stock_data = load_ohlcv_from_lakehouse(selected_ticker, use_athena=use_athena)
        stock_info, stock_news = get_stock_metadata(selected_ticker)
        if stock_data.empty:
            # Fallback to live yfinance if ticker wasn't ingested in batch yet
            stock_data, stock_info, stock_news, error_message = get_stock_data(selected_ticker)
        else:
            error_message = None
    except Exception as _e:
        if use_athena:
            st.error(
                f"AWS Athena query failed. Check your AWS credentials, Glue table, "
                f"and network access. Details: {_e}"
            )
            st.stop()
        stock_data, stock_info, stock_news, error_message = get_stock_data(selected_ticker)
else:
    stock_data, stock_info, stock_news, error_message = get_stock_data(selected_ticker)

if error_message:
    st.error(f"🚫 {error_message}")
    st.stop()

if stock_data.empty or not stock_info:
    st.error("Could not retrieve data. Please check symbol or try again.")
    st.stop()

company_name = stock_info.get('longName', stock_symbol)
currency     = stock_info.get('currency', 'INR')

# Fintech Stock Display Card
last_p  = stock_info.get('currentPrice', 0)
prev_c  = stock_info.get('previousClose', 0)
change_val = last_p - prev_c if last_p and prev_c else 0
change_pct = (change_val / prev_c * 100) if prev_c else 0
change_color = "#22c55e" if change_val >= 0 else "#ef4444"
change_sign = "+" if change_val >= 0 else ""

st.markdown(f"""
<div style="background:#111827;border-radius:12px;padding:28px;margin-bottom:28px;border:1px solid #334155;box-shadow:0 4px 6px -1px rgba(0,0,0,0.3);">
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:20px;">
        <div>
            <div style="font-size:1.25rem;font-weight:600;color:#e5e7eb;">{company_name}</div>
            <div style="font-size:0.875rem;color:#9ca3af;margin-top:6px;">{stock_symbol} · {stock_info.get('sector','N/A')} · {stock_info.get('exchange','NSE')}</div>
        </div>
        <div style="text-align:right;">
            <div style="font-size:2.25rem;font-weight:700;color:#e5e7eb;font-family:'Inter',sans-serif;">{last_p:,.2f} <span style="font-size:0.9rem;color:#6b7280;font-weight:500;">{currency}</span></div>
            <div style="font-size:0.95rem;color:{change_color};font-weight:600;margin-top:4px;">
                {change_sign}{change_val:.2f} ({change_sign}{change_pct:.2f}%) Today
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Filter data by date range
data = stock_data[(stock_data.index.date >= start_date) & (stock_data.index.date <= end_date)]
if data.empty:
    st.warning(f"⚠️ No data for {company_name} between {start_date} and {end_date}. Adjust date range.")
    st.stop()
if 'Close' not in data.columns:
    st.error("❌ Data integrity issue: 'Close' column missing.")
    st.stop()

# ── TABS ───────────────────────────────────────────────────────────────
# ── PRO TABS ──────────────────────────────────────────────────────────
(tab_summary, tab_chart, tab_technicals, tab_fundamentals, tab_news_sentiment, tab_signals, tab_earnings, tab_paper_trading,
 tab_comparison, tab_calculator, tab_market_update, tab_pipeline) = st.tabs([
    "📋 Summary",
    "📈 Chart",
    "⚡ Technicals",
    "🏢 Fundamentals",
    "📰 News & Sentiment",
    "🎯 Signals",
    "📊 Earnings",
    "💼 Portfolio",
    "⚖️ Compare",
    "🧮 Calculator",
    "🌍 Market Overview",
    "🛠️ Pipeline Health"
])


# ══════════════════════════════════════════════════════════════════════
# TAB 1 — SUMMARY
# ══════════════════════════════════════════════════════════════════════
with tab_summary:
    # Key Metrics (Price already shown in black card header)
    st.markdown("#### Key Metrics")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Volume", format_large_number(stock_info.get('volume')))
        st.metric("Avg Volume", format_large_number(stock_info.get('averageVolume')))
    with c2:
        st.metric("Day High", safe_format(stock_info.get('dayHigh')))
        st.metric("Day Low", safe_format(stock_info.get('dayLow')))
    with c3:
        st.metric("Market Cap", format_large_number(stock_info.get('marketCap')))
        st.metric("Enterprise Value", format_large_number(stock_info.get('enterpriseValue')))
    with c4:
        beta = stock_info.get('beta')
        st.metric("Beta", f"{beta:.2f}" if beta else "N/A")
        st.metric("P/E Ratio", safe_format(stock_info.get('trailingPE')))

    st.markdown("---")
    # Period Performance
    st.markdown(f"#### Performance: {start_date.strftime('%b %d, %Y')} → {end_date.strftime('%b %d, %Y')}")
    c1, c2, c3, c4 = st.columns(4)
    init_p = data['Close'].iloc[0]; fin_p = data['Close'].iloc[-1]
    pr = (fin_p - init_p) / init_p
    c1.metric("Period High", safe_format(data['High'].max(),  prefix="₹"))
    c2.metric("Period Low",  safe_format(data['Low'].min(),   prefix="₹"))
    c3.metric("Period Return", f"{pr:.2%}")
    c4.metric("52W High", safe_format(stock_info.get('fiftyTwoWeekHigh'), prefix="₹"))

    st.markdown("---")
    # Risk & Return
    st.markdown("#### 📊 Risk & Return Analysis")
    try:
        rm = calculate_risk_metrics(data)
        c1, c2, c3 = st.columns(3)
        with c1:
            ar = rm['Annual Return']*100
            st.metric("Annual Return", f"{ar:.2f}%", "↑ Positive" if ar>0 else "↓ Negative", delta_color="off")
            sh = rm['Sharpe Ratio']
            q  = "✅ Excellent" if sh>2 else "✅ Good" if sh>1 else "⚠️ Fair" if sh>0.5 else "❌ Poor"
            st.metric("Sharpe Ratio", f"{sh:.2f}", q, delta_color="off")
        with c2:
            av = rm['Annual Volatility']*100
            st.metric("Ann. Volatility", f"{av:.2f}%", "Low" if av<15 else "Med" if av<30 else "High", delta_color="off")
            st.metric("Sortino Ratio", f"{rm['Sortino Ratio']:.2f}", delta_color="off")
        with c3:
            md = rm['Max Drawdown']*100
            st.metric("Max Drawdown", f"{md:.2f}%", "OK" if md>-30 else "Risky", delta_color="off")
            st.metric("Calmar Ratio", f"{rm['Calmar Ratio']:.2f}", delta_color="off")
    except Exception as e:
        st.error(f"Risk metric error: {e}")

    show_disclaimer()


# ══════════════════════════════════════════════════════════════════════
# TAB 2 — CHART
# ══════════════════════════════════════════════════════════════════════
with tab_chart:
    chart_type = st.radio("Chart Type", ["Candlestick", "Line", "Area"], horizontal=True)

    subplot_rows = 1 + (1 if show_rsi else 0) + (1 if show_macd else 0) + 1  # +1 volume
    heights = [0.55] + [0.15]*(subplot_rows-2) + [0.10]
    if len(heights) < subplot_rows: heights = [0.55] + [0.15]*(subplot_rows-2) + [0.10]

    fig = make_subplots(rows=subplot_rows, cols=1, shared_xaxes=True,
                        vertical_spacing=0.025, row_heights=heights)

    if chart_type == 'Candlestick':
        fig.add_trace(go.Candlestick(x=data.index,open=data['Open'],high=data['High'],low=data['Low'],close=data['Close'],name='Price',
                                      increasing_line_color='#00ff88', decreasing_line_color='#ff3860',
                                      increasing_fillcolor='rgba(0,255,136,0.7)', decreasing_fillcolor='rgba(255,56,96,0.7)'), row=1, col=1)
    elif chart_type == 'Line':
        fig.add_trace(go.Scatter(x=data.index,y=data['Close'],name='Price',line=dict(color='#00d4ff',width=2)), row=1, col=1)
    else:  # Area
        fig.add_trace(go.Scatter(x=data.index,y=data['Close'],name='Price',fill='tozeroy',
                                  fillcolor='rgba(0,212,255,0.08)',line=dict(color='#00d4ff',width=2)), row=1, col=1)

    if show_ma:
        clrs = ['#ffd700','#ff6b35','#a855f7','#00ff88']
        for i,p in enumerate(ma_periods):
            fig.add_trace(go.Scatter(x=data.index,y=calculate_ma(data,p),name=f'MA{p}',
                                      line=dict(color=clrs[i%len(clrs)],width=1.5,dash='dot')), row=1, col=1)

    if show_bbands:
        bm, bu, bl = calculate_bollinger_bands(data)
        fig.add_trace(go.Scatter(x=data.index,y=bl,name='BB Lower',line=dict(color='rgba(0,212,255,0.4)',width=1,dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index,y=bu,name='BB Upper',fill='tonexty',fillcolor='rgba(0,212,255,0.05)',
                                  line=dict(color='rgba(0,212,255,0.4)',width=1,dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index,y=bm,name='BB Mid',line=dict(color='rgba(255,255,255,0.3)',width=1)), row=1, col=1)

    h52 = stock_info.get('fiftyTwoWeekHigh'); l52 = stock_info.get('fiftyTwoWeekLow')
    if h52: fig.add_hline(y=h52,line_dash="dot",line_color="rgba(255,56,96,0.5)",annotation_text=f"52W High ₹{h52:,.2f}",annotation_position="bottom right",row=1,col=1)
    if l52: fig.add_hline(y=l52,line_dash="dot",line_color="rgba(0,255,136,0.5)",annotation_text=f"52W Low ₹{l52:,.2f}",annotation_position="top right",row=1,col=1)

    cur = 2
    if show_rsi:
        rsi = calculate_rsi(data)
        fig.add_trace(go.Scatter(x=data.index,y=rsi,name='RSI',line=dict(color='#a855f7',width=1.5)), row=cur, col=1)
        fig.add_hline(y=70,line_dash="dash",line_color="rgba(255,56,96,0.5)",row=cur,col=1)
        fig.add_hline(y=30,line_dash="dash",line_color="rgba(0,255,136,0.5)",row=cur,col=1)
        fig.update_yaxes(title_text="RSI",range=[0,100],row=cur,col=1); cur+=1

    if show_macd:
        macd,sig,hist_m = calculate_macd(data)
        hc = ['#00ff88' if v>=0 else '#ff3860' for v in hist_m]
        fig.add_trace(go.Bar(x=data.index,y=hist_m,name='MACD Hist',marker_color=hc,opacity=0.7), row=cur, col=1)
        fig.add_trace(go.Scatter(x=data.index,y=macd,name='MACD',line=dict(color='#00d4ff',width=1.5)), row=cur, col=1)
        fig.add_trace(go.Scatter(x=data.index,y=sig,name='Signal',line=dict(color='#ffd700',width=1.5)), row=cur, col=1)
        fig.update_yaxes(title_text="MACD",row=cur,col=1); cur+=1

    vc = ['#00ff88' if r['Close']>=r['Open'] else '#ff3860' for _,r in data.iterrows()]
    fig.add_trace(go.Bar(x=data.index,y=data['Volume'],name='Volume',marker_color=vc,opacity=0.6), row=cur, col=1)
    fig.update_yaxes(title_text="Volume",row=cur,col=1)

    fig.update_layout(**pl(height=800,
                      title=dict(text=f"<b>{company_name}</b> — Interactive Chart",font=dict(color='#e2e8f0',size=14)),
                      xaxis_rangeslider_visible=False))
    fig.update_yaxes(title_text=f"Price ({currency})", row=1, col=1)
    st.plotly_chart(fig, use_container_width=True)
    show_disclaimer()


# ══════════════════════════════════════════════════════════════════════
# TAB 3 — TECHNICALS
# ══════════════════════════════════════════════════════════════════════
with tab_technicals:
    sel = []
    if show_rsi:  sel.append("RSI")
    if show_macd: sel.append("MACD")
    if show_stoch:sel.append("Stochastic")
    if show_aroon:sel.append("Aroon")
    if show_obv:  sel.append("OBV")
    if show_atr:  sel.append("ATR")
    if show_mfi:  sel.append("MFI")
    if show_adx:  sel.append("ADX")

    if not sel:
        st.info("Select indicators from the sidebar to display plots.")
    else:
        tabs_tech = st.tabs(sel)
        for i, ind in enumerate(sel):
            with tabs_tech[i]:
                fig = go.Figure()
                if ind == "RSI":
                    r = calculate_rsi(data)
                    fig.add_trace(go.Scatter(x=data.index,y=r,name='RSI',line=dict(color='#a855f7',width=2),fill='tozeroy',fillcolor='rgba(168,85,247,0.08)'))
                    fig.add_hline(y=70,line_dash="dash",line_color="rgba(255,56,96,0.6)",annotation_text="Overbought 70")
                    fig.add_hline(y=30,line_dash="dash",line_color="rgba(0,255,136,0.6)",annotation_text="Oversold 30")
                    fig.update_layout(**pl(title="RSI (14)",height=380))
                elif ind == "MACD":
                    macd,sig,hist_m = calculate_macd(data)
                    hc = ['#00ff88' if v>=0 else '#ff3860' for v in hist_m]
                    fig.add_trace(go.Bar(x=data.index,y=hist_m,name='Histogram',marker_color=hc,opacity=0.8))
                    fig.add_trace(go.Scatter(x=data.index,y=macd,name='MACD',line=dict(color='#00d4ff',width=2)))
                    fig.add_trace(go.Scatter(x=data.index,y=sig,name='Signal',line=dict(color='#ffd700',width=2)))
                    fig.update_layout(**pl(title="MACD (12,26,9)",height=380))
                elif ind == "Stochastic":
                    k,d = calculate_stochastic(data)
                    fig.add_trace(go.Scatter(x=data.index,y=k,name='%K',line=dict(color='#00d4ff',width=2)))
                    fig.add_trace(go.Scatter(x=data.index,y=d,name='%D',line=dict(color='#ffd700',width=2)))
                    fig.add_hline(y=80,line_dash="dash",line_color="rgba(255,56,96,0.5)")
                    fig.add_hline(y=20,line_dash="dash",line_color="rgba(0,255,136,0.5)")
                    fig.update_layout(**pl(title="Stochastic Oscillator (14,3)",height=380))
                elif ind == "Aroon":
                    up,dn,osc = calculate_aroon(data)
                    fig.add_trace(go.Scatter(x=data.index,y=up,name='Aroon Up',line=dict(color='#00ff88',width=2)))
                    fig.add_trace(go.Scatter(x=data.index,y=dn,name='Aroon Down',line=dict(color='#ff3860',width=2)))
                    fig.update_layout(**pl(title="Aroon Indicator (25)",height=380))
                elif ind == "OBV":
                    obv = calculate_obv(data)
                    fig.add_trace(go.Scatter(x=data.index,y=obv,name='OBV',line=dict(color='#00d4ff',width=2),fill='tozeroy',fillcolor='rgba(0,212,255,0.08)'))
                    fig.update_layout(**pl(title="On-Balance Volume (OBV)",height=380))
                elif ind == "ATR":
                    atr = calculate_atr(data)
                    fig.add_trace(go.Scatter(x=data.index,y=atr,name='ATR',line=dict(color='#ffd700',width=2)))
                    fig.update_layout(**pl(title="Average True Range (ATR 14)",height=380))
                elif ind == "MFI":
                    mfi = calculate_mfi(data)
                    fig.add_trace(go.Scatter(x=data.index,y=mfi,name='MFI',line=dict(color='#00ff88',width=2),fill='tozeroy',fillcolor='rgba(0,255,136,0.08)'))
                    fig.add_hline(y=80,line_dash="dash",line_color="rgba(255,56,96,0.5)",annotation_text="Overbought 80")
                    fig.add_hline(y=20,line_dash="dash",line_color="rgba(0,255,136,0.5)",annotation_text="Oversold 20")
                    fig.update_layout(**pl(title="Money Flow Index (MFI 14)",height=380))
                elif ind == "ADX":
                    adx,pdi,mdi = calculate_adx(data)
                    fig.add_trace(go.Scatter(x=data.index,y=adx,name='ADX',line=dict(color='#e2e8f0',width=2.5)))
                    fig.add_trace(go.Scatter(x=data.index,y=pdi,name='+DI',line=dict(color='#00ff88',width=1.5)))
                    fig.add_trace(go.Scatter(x=data.index,y=mdi,name='-DI',line=dict(color='#ff3860',width=1.5)))
                    fig.add_hline(y=25,line_dash="dash",line_color="rgba(255,215,0,0.4)",annotation_text="Trend Threshold 25")
                    fig.update_layout(**pl(title="Average Directional Index (ADX 14)",height=380))
                st.plotly_chart(fig, use_container_width=True)
    show_disclaimer()


# ══════════════════════════════════════════════════════════════════════
# TAB 4 — FUNDAMENTALS
# ══════════════════════════════════════════════════════════════════════
with tab_fundamentals:
    with st.expander("🏢 Company Profile", expanded=True):
        c1, c2 = st.columns([2,1])
        with c1:
            st.markdown(f"### {company_name}")
            st.markdown(f"**Sector:** `{stock_info.get('sector','N/A')}` | **Industry:** `{stock_info.get('industry','N/A')}` | **Employees:** `{stock_info.get('fullTimeEmployees',0):,}`")
            st.info(stock_info.get('longBusinessSummary','No summary available.')[:800]+"...")
        with c2:
            if stock_info.get('website'): st.link_button("🌐 Website", stock_info['website'], use_container_width=True)
            parts = [stock_info.get('address1'), stock_info.get('city'), stock_info.get('country')]
            st.write(", ".join(p for p in parts if p) or "N/A")
            if stock_info.get('phone'): st.write(f"📞 {stock_info['phone']}")

    with st.expander("📊 Key Ratios"):
        cc = st.columns(4)
        cc[0].metric("P/E (TTM)",    safe_format(stock_info.get('trailingPE')))
        cc[1].metric("Forward P/E",  safe_format(stock_info.get('forwardPE')))
        cc[2].metric("P/B",          safe_format(stock_info.get('priceToBook')))
        cc[3].metric("P/S (TTM)",    safe_format(stock_info.get('priceToSalesTrailing12Months')))
        cc[0].metric("ROE",  f"{stock_info.get('returnOnEquity',0)*100:.2f}%" if stock_info.get('returnOnEquity') else "N/A")
        cc[1].metric("ROA",  f"{stock_info.get('returnOnAssets',0)*100:.2f}%" if stock_info.get('returnOnAssets') else "N/A")
        cc[2].metric("D/E",  safe_format(stock_info.get('debtToEquity')))
        cc[3].metric("EV/R", safe_format(stock_info.get('enterpriseToRevenue')))

    with st.expander("💰 Dividend Info"):
        dr = stock_info.get('dividendRate')
        if dr:
            dc = st.columns(3)
            dc[0].metric("Dividend Rate", safe_format(dr))
            dc[1].metric("Yield", f"{stock_info.get('dividendYield',0)*100:.2f}%")
            ld = stock_info.get('lastDividendDate')
            dc[2].metric("Last Dividend", datetime.fromtimestamp(ld).strftime('%Y-%m-%d') if ld else "N/A")
        else:
            st.info("No dividends currently paid.")

    show_disclaimer()


# ══════════════════════════════════════════════════════════════════════
# TAB 5 — NEWS & SENTIMENT
# ══════════════════════════════════════════════════════════════════════

with tab_news_sentiment:
    st.markdown(
        """
        <div style="padding: 8px 0 18px 0;">
            <div style="color:#38bdf8;font-size:11px;font-weight:700;
                        letter-spacing:2px;text-transform:uppercase;">
                MARKET INTELLIGENCE
            </div>
            <div style="font-size:30px;font-weight:800;color:#f8fafc;
                        margin-top:5px;">
                News &amp; Sentiment
            </div>
            <div style="color:#94a3b8;font-size:14px;margin-top:5px;">
                Latest market coverage and company-specific developments
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    news_col, refresh_col = st.columns([4, 1])
    with news_col:
        st.markdown(f"**{company_name}** · `{selected_ticker}`")
    with refresh_col:
        if st.button("↻ Refresh News", key="refresh_news_feed", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    with st.expander("⚙️ News feed settings", expanded=False):
        news_api_key = st.text_input(
            "NewsAPI Key (optional)",
            value=NEWSAPI_KEY,
            type="password",
            placeholder="No key? Uses Yahoo Finance, then Google News RSS",
            key="news_api_key_input",
        )

    articles, err = None, None

    if news_api_key:
        with st.spinner("Fetching latest news..."):
            articles, err = get_news_from_api(news_api_key, company_name)
            if err:
                st.warning(
                    f"NewsAPI: {err}. Falling back to Yahoo Finance, "
                    "then Google News RSS."
                )

    feed_source = "NewsAPI"

    if not articles:
        with st.spinner("Loading Yahoo Finance / Google News RSS..."):
            articles, feed_source = resolve_fallback_news(
                stock_news,
                selected_ticker,
                company_name,
                google_news_fetcher=get_google_news_rss,
            )

    valid_articles = []

    for article in articles or []:
        if not isinstance(article, dict):
            continue

        title = str(article.get("title") or "").strip()
        url = str(article.get("url") or article.get("link") or "").strip()

        if not title or not url or title == "[Removed]":
            continue

        if not url.startswith(("https://", "http://")):
            continue

        valid_articles.append(article)

    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:9px;
                    margin:12px 0 18px 0;">
            <span style="width:8px;height:8px;border-radius:50%;
                         background:#22c55e;display:inline-block;"></span>
            <span style="color:#94a3b8;font-size:12px;">
                SOURCE: {html.escape(feed_source.upper())}
            </span>
            <span style="color:#64748b;font-size:12px;">|</span>
            <span style="color:#94a3b8;font-size:12px;">
                {len(valid_articles)} ARTICLES
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if valid_articles:
        st.markdown("### Latest coverage")

        for index, article in enumerate(valid_articles):
            title = str(article.get("title") or "").strip()
            url = str(article.get("url") or article.get("link") or "").strip()
            image_url = article.get("urlToImage")
            description = str(article.get("description") or "").strip()
            source_data = article.get("source") or {}
            source_name = (
                source_data.get("name", "Market News")
                if isinstance(source_data, dict)
                else str(source_data)
            )
            published = str(article.get("publishedAt") or "").strip()

            if published:
                try:
                    published = datetime.fromisoformat(
                        published.replace("Z", "+00:00")
                    ).strftime("%d %b %Y · %H:%M")
                except (ValueError, TypeError):
                    pass

            safe_title = html.escape(title)
            safe_source = html.escape(str(source_name))
            safe_description = html.escape(description[:320])
            safe_url = html.escape(url, quote=True)

            with st.container(border=True):
                image_col, content_col = st.columns([1.25, 3.75], gap="large")

                with image_col:
                    if image_url and str(image_url).startswith(("https://", "http://")):
                        try:
                            st.image(image_url, use_container_width=True)
                        except Exception:
                            st.markdown(
                                """
                                <div style="height:145px;border-radius:10px;
                                    background:linear-gradient(135deg,#172554,#0f172a);
                                    display:flex;align-items:center;
                                    justify-content:center;color:#38bdf8;
                                    font-size:30px;">✦</div>
                                """,
                                unsafe_allow_html=True,
                            )
                    else:
                        st.markdown(
                            """
                            <div style="height:145px;border-radius:10px;
                                background:linear-gradient(135deg,#172554,#0f172a);
                                display:flex;align-items:center;
                                justify-content:center;color:#38bdf8;
                                font-size:30px;">✦</div>
                            """,
                            unsafe_allow_html=True,
                        )

                with content_col:
                    st.markdown(
                        f"""
                        <div style="color:#38bdf8;font-size:10px;
                                    font-weight:700;letter-spacing:1.4px;
                                    text-transform:uppercase;margin-bottom:8px;">
                            {safe_source}
                        </div>
                        <div style="font-size:17px;font-weight:700;
                                    line-height:1.45;color:#f1f5f9;">
                            {safe_title}
                        </div>
                        <div style="color:#64748b;font-size:11px;
                                    margin-top:8px;">
                            {html.escape(published or "Publication date unavailable")}
                        </div>
                        <div style="color:#94a3b8;font-size:13px;
                                    line-height:1.55;margin-top:10px;">
                            {safe_description}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"[Read full article ↗]({url})")

    else:
        st.info(
            "No news articles are currently available from NewsAPI, "
            "Yahoo Finance, or Google News RSS."
        )

    show_disclaimer()

# ══════════════════════════════════════════════════════════════════════
# NEWS & SENTIMENT — SENTIMENT ANALYSIS
# ══════════════════════════════════════════════════════════════════════
with tab_news_sentiment:
    st.markdown("---")

    st.markdown(
        f"""
        <div style="padding:8px 0 18px 0;">
            <div style="color:#38bdf8;font-size:11px;font-weight:700;
                        letter-spacing:2px;text-transform:uppercase;">
                MARKET MOOD
            </div>
            <div style="font-size:25px;font-weight:800;color:#f8fafc;
                        margin-top:5px;">
                Sentiment Intelligence
            </div>
            <div style="color:#94a3b8;font-size:13px;margin-top:5px;">
                VADER-based headline analysis for {html.escape(str(company_name))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    articles_s = articles[:20] if articles else []

    if articles_s:
        pos = neg = neu = 0
        polarities = []
        rows = []

        for idx, item in enumerate(articles_s[:15]):
            try:
                if not isinstance(item, dict):
                    continue

                title = str(item.get("title") or "").strip()
                description = str(item.get("description") or "")
                text = f"{title} {description}"

                if not title:
                    continue

                sent, pol, col = analyze_sentiment(text)

                if sent == "Positive":
                    pos += 1
                elif sent == "Negative":
                    neg += 1
                else:
                    neu += 1

                polarities.append(pol)
                reason, short_reason, long_reason = get_sentiment_reasoning(
                    text, sent
                )

                source_data = item.get("source") or {}
                source = (
                    source_data.get("name", "Market News")
                    if isinstance(source_data, dict)
                    else str(source_data)
                )

                rows.append(
                    {
                        "No": idx + 1,
                        "Title": title,
                        "Sentiment": sent,
                        "Polarity": pol,
                        "Color": col,
                        "Reason": reason,
                        "Short": short_reason,
                        "Long": long_reason,
                        "Source": source,
                        "Date": str(item.get("publishedAt") or "")[:10],
                        "URL": item.get("url") or item.get("link") or "",
                    }
                )

            except Exception:
                continue

        total = len(rows)

        if rows:
            overall_polarity = float(np.mean(polarities))

            verdict = (
                "BULLISH"
                if overall_polarity > 0.1
                else "BEARISH"
                if overall_polarity < -0.1
                else "NEUTRAL"
            )

            st.markdown("### Market sentiment overview")

            metric_cols = st.columns(4)

            metrics = [
                ("ANALYSED ARTICLES", str(total), "#38bdf8"),
                ("POSITIVE", f"{pos} · {pos / total * 100:.0f}%", "#22c55e"),
                ("NEGATIVE", f"{neg} · {neg / total * 100:.0f}%", "#f87171"),
                ("NEUTRAL", f"{neu} · {neu / total * 100:.0f}%", "#94a3b8"),
            ]

            for column, (label, value, accent) in zip(metric_cols, metrics):
                with column:
                    st.markdown(
                        f"""
                        <div style="background:linear-gradient(145deg,#111c30,#0b1220);
                                    border:1px solid rgba(148,163,184,0.14);
                                    border-radius:12px;padding:17px 14px;
                                    min-height:105px;">
                            <div style="color:#94a3b8;font-size:10px;
                                        font-weight:700;letter-spacing:1.2px;">
                                {label}
                            </div>
                            <div style="color:{accent};font-size:24px;
                                        font-weight:800;margin-top:13px;">
                                {value}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            verdict_color = (
                "#22c55e"
                if verdict == "BULLISH"
                else "#f87171"
                if verdict == "BEARISH"
                else "#94a3b8"
            )

            st.markdown(
                f"""
                <div style="margin:15px 0 22px 0;padding:15px 18px;
                            background:#101a2b;border:1px solid
                            rgba(148,163,184,0.14);border-radius:12px;">
                    <span style="color:#94a3b8;font-size:11px;
                                 letter-spacing:1.2px;font-weight:700;">
                        OVERALL HEADLINE SENTIMENT
                    </span>
                    <span style="float:right;color:{verdict_color};
                                 font-size:16px;font-weight:800;">
                        {verdict}
                    </span>
                    <div style="color:#cbd5e1;font-size:12px;margin-top:7px;">
                        Average polarity: {overall_polarity:.3f}
                        &nbsp; · &nbsp; Based on {total} analysed articles
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("### Article-level sentiment")

            sentiment_filter = st.selectbox(
                "Filter articles",
                ["All", "Positive", "Negative", "Neutral"],
                key="sentiment_article_filter",
            )

            filtered_rows = (
                rows
                if sentiment_filter == "All"
                else [r for r in rows if r["Sentiment"] == sentiment_filter]
            )

            st.caption(
                f"Showing {len(filtered_rows)} of {total} analysed articles"
            )

            for row in filtered_rows:
                emoji = (
                    "🟢"
                    if row["Sentiment"] == "Positive"
                    else "🔴"
                    if row["Sentiment"] == "Negative"
                    else "⚪"
                )

                with st.expander(
                    f"{emoji} {row['Title'][:100]}",
                    expanded=False,
                ):
                    st.caption(
                        f"{row['Source']} · {row['Date'] or 'Date unavailable'}"
                    )

                    st.markdown(
                        f"**Sentiment:** {row['Sentiment']}  "
                        f"· **Polarity:** `{row['Polarity']:.3f}`"
                    )

                    st.write(f"**Analysis:** {row['Reason']}")

                    short_col, long_col = st.columns(2)

                    with short_col:
                        st.markdown("**Short-term perspective**")
                        st.write(row["Short"])

                    with long_col:
                        st.markdown("**Long-term perspective**")
                        st.write(row["Long"])

                    if row["URL"] and str(row["URL"]).startswith(("https://", "http://")):
                        st.markdown(f"[Read original article ↗]({row['URL']})")

            st.markdown("---")
            st.markdown("### Sentiment analytics")

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                fig_pie = go.Figure(
                    go.Pie(
                        labels=["Positive", "Negative", "Neutral"],
                        values=[pos, neg, neu],
                        marker=dict(
                            colors=["#22c55e", "#f87171", "#64748b"]
                        ),
                        hole=0.62,
                        textinfo="label+percent",
                    )
                )

                fig_pie.update_layout(
    **{
        **pl(height=340, title="Sentiment distribution"),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": dict(color="#cbd5e1"),
        "legend": dict(orientation="h", y=-0.12),
    }
)

                st.plotly_chart(fig_pie, use_container_width=True)

            with chart_col2:
                fig_polarity = go.Figure(
                    go.Scatter(
                        x=[r["No"] for r in rows],
                        y=[r["Polarity"] for r in rows],
                        mode="lines+markers",
                        fill="tozeroy",
                        fillcolor="rgba(56,189,248,0.08)",
                        line=dict(color="#38bdf8", width=2),
                        marker=dict(size=7),
                    )
                )

                fig_polarity.add_hline(
                    y=0,
                    line_dash="dash",
                    line_color="rgba(255,255,255,0.3)",
                )

                fig_polarity.update_layout(
    **{
        **pl(
            height=340,
            title="Polarity by article",
            xaxis_title="Article number",
            yaxis_title="Polarity",
        ),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": dict(color="#cbd5e1"),
    }
)

                st.plotly_chart(fig_polarity, use_container_width=True)

        else:
            st.info("No articles could be analysed for sentiment.")

    else:
        st.info(
            "No news articles found. Provide a NewsAPI key or select "
            "a more liquid stock."
        )

    show_disclaimer()



# ══════════════════════════════════════════════════════════════════════
# TAB — PREMIUM TRADING SIGNALS
# ══════════════════════════════════════════════════════════════════════
with tab_signals:
    st.markdown(f"""
    <div class="neon-card" style="padding:22px;margin-bottom:18px">
        <div style="font-size:0.68rem;color:#00d4ff;letter-spacing:3px;font-weight:700">
            QUANTITATIVE INTELLIGENCE
        </div>
        <div style="font-size:1.65rem;font-weight:800;color:#f1f5f9;margin-top:7px">
            Trading Signals
        </div>
        <div style="font-size:0.85rem;color:#94a3b8;margin-top:6px">
            {html.escape(str(company_name))} · {html.escape(str(stock_symbol))} · Multi-indicator technical analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

    try:
        signal_df = generate_trading_signals(data)
        if signal_df is None or signal_df.empty:
            st.warning("At least 30 valid OHLCV observations are required to calculate trading signals.")
        else:
            latest = signal_df.iloc[-1]
            signal_value = float(latest.get("Signal", 0) or 0)
            confidence = float(latest.get("Confidence", 0) or 0)
            raw_score = float(latest.get("Raw_Score", 0) or 0)
            close_now = float(pd.to_numeric(data["Close"], errors="coerce").dropna().iloc[-1])

            signal_columns = [
                "RSI_Signal", "MACD_Signal", "MA_Signal", "Stoch_Signal",
                "BB_Signal", "Mom_Signal", "Vol_Signal", "VWAP_Signal",
                "CCI_Signal", "WR_Signal", "ADX_Signal",
            ]
            votes = pd.to_numeric(latest.reindex(signal_columns), errors="coerce").fillna(0)
            bullish_votes = int((votes > 0).sum())
            bearish_votes = int((votes < 0).sum())
            neutral_votes = int((votes == 0).sum())

            if signal_value >= 1:
                verdict, accent = "STRONG BUY", "#00ff88"
            elif signal_value >= 0.75:
                verdict, accent = "BUY", "#4ade80"
            elif signal_value <= -1:
                verdict, accent = "STRONG SELL", "#ff3860"
            elif signal_value <= -0.75:
                verdict, accent = "SELL", "#f97316"
            else:
                verdict, accent = "NEUTRAL", "#facc15"

            st.markdown(f"""
            <div class="neon-card" style="padding:22px;text-align:center;border:1px solid {accent}66;margin-bottom:16px">
                <div style="font-size:0.68rem;color:#94a3b8;letter-spacing:3px">LATEST TECHNICAL VERDICT</div>
                <div style="font-size:2.1rem;font-weight:900;color:{accent};margin:10px 0">{verdict}</div>
                <div style="font-size:0.82rem;color:#94a3b8">Rule-based indicator score · Not an investment recommendation</div>
            </div>
            """, unsafe_allow_html=True)

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Latest Close", f"₹{close_now:,.2f}")
            k2.metric("Signal Confidence", f"{confidence:.1f}%")
            k3.metric("Weighted Score", f"{raw_score:+.2f}")
            k4.metric("Bullish Votes", f"{bullish_votes}/11")
            k5.metric("Bearish Votes", f"{bearish_votes}/11")

            signal_history = signal_df.reindex(data.index).copy()
            signal_history["Close"] = pd.to_numeric(data["Close"], errors="coerce")
            buy_points = signal_history[signal_history["Signal"] >= 0.75]
            sell_points = signal_history[signal_history["Signal"] <= -0.75]

            st.markdown("##### 📈 Price & Signal History")
            fig_signal_price = go.Figure()
            fig_signal_price.add_trace(go.Scatter(
                x=signal_history.index, y=signal_history["Close"],
                mode="lines", name="Close Price",
                line=dict(color="#38bdf8", width=2),
            ))
            if not buy_points.empty:
                fig_signal_price.add_trace(go.Scatter(
                    x=buy_points.index, y=buy_points["Close"],
                    mode="markers", name="Buy Signal",
                    marker=dict(color="#00ff88", size=10, symbol="triangle-up"),
                ))
            if not sell_points.empty:
                fig_signal_price.add_trace(go.Scatter(
                    x=sell_points.index, y=sell_points["Close"],
                    mode="markers", name="Sell Signal",
                    marker=dict(color="#ff3860", size=10, symbol="triangle-down"),
                ))
            fig_signal_price.update_layout(**pl(
                height=430,
                title=f"{stock_symbol} — Historical Technical Signals",
                yaxis_title="Price (₹)",
            ))
            st.plotly_chart(
                fig_signal_price, use_container_width=True,
                key="signals_price_history_chart",
            )

            st.markdown("##### 🎯 Current Indicator Breakdown")
            indicator_map = [
                ("RSI (14)", "RSI_Signal", "RSI"),
                ("MACD", "MACD_Signal", None),
                ("Moving Average", "MA_Signal", None),
                ("Stochastic", "Stoch_Signal", None),
                ("Bollinger Bands", "BB_Signal", None),
                ("Momentum", "Mom_Signal", None),
                ("Volume", "Vol_Signal", None),
                ("VWAP", "VWAP_Signal", None),
                ("CCI", "CCI_Signal", None),
                ("Williams %R", "WR_Signal", None),
                ("ADX", "ADX_Signal", None),
            ]
            indicator_rows = []
            for label, signal_col, value_col in indicator_map:
                value = float(latest.get(signal_col, 0) or 0)
                direction = "BUY" if value > 0 else "SELL" if value < 0 else "NEUTRAL"
                current_value = latest.get(value_col) if value_col else None
                indicator_rows.append({
                    "Indicator": label,
                    "Current Value": round(float(current_value), 2) if current_value is not None and pd.notna(current_value) else "—",
                    "Signal": direction,
                })
            st.dataframe(pd.DataFrame(indicator_rows), use_container_width=True, hide_index=True)

            st.markdown("##### 📊 Weighted Signal Strength")
            fig_signal_score = go.Figure()
            fig_signal_score.add_trace(go.Scatter(
                x=signal_history.index, y=signal_history["Raw_Score"],
                mode="lines", name="Weighted Score",
                line=dict(color="#a78bfa", width=2), fill="tozeroy",
            ))
            fig_signal_score.add_hline(y=4.0, line_dash="dash", line_color="#00ff88")
            fig_signal_score.add_hline(y=-4.0, line_dash="dash", line_color="#ff3860")
            fig_signal_score.add_hline(y=0, line_color="#64748b")
            fig_signal_score.update_layout(**pl(
                height=300, title="Indicator Consensus Score", yaxis_title="Weighted Score"
            ))
            st.plotly_chart(
                fig_signal_score, use_container_width=True,
                key="signals_weighted_score_chart",
            )
            st.caption(
                f"Other votes: {neutral_votes} neutral. Signals combine RSI, MACD, moving averages, "
                "stochastic, Bollinger Bands, momentum, volume, VWAP, CCI, Williams %R and ADX. "
                "Historical markers show rule triggers, not verified profitable trades."
            )
    except Exception as exc:
        logger.exception("Trading Signals tab failed")
        st.error(f"Trading Signals could not be rendered: {exc}")

    show_disclaimer()


# TAB — EARNINGS DASHBOARD
# ══════════════════════════════════════════════════════════════════════
with tab_earnings:
    st.markdown(f"#### 📊 Earnings Dashboard — {company_name}")
    sym_key = NSE_STOCKS.get(stock_symbol, stock_symbol)
    with st.spinner("Loading earnings data..."):
        edata = get_earnings_data(sym_key)

    if not edata:
        st.error("Could not load earnings data for this stock.")
    else:
        einfo    = edata.get('info', stock_info)
        ecal     = edata.get('calendar', {})
        ehist    = edata.get('earnings_history', pd.DataFrame())
        income_q = edata.get('income_quarterly', pd.DataFrame())
        peers    = edata.get('peers', [])

        # ── ROW 1: 3 cards on left + Analyst on right (full height) ────
        left_col, right_col = st.columns([2, 1.2])

        # LEFT COLUMN: 3 cards stacked
        with left_col:
            # Card 1: Upcoming Earnings
            earn_date = ecal.get('Earnings Date', ecal.get('earningsDate', None))
            if hasattr(earn_date, '__iter__') and not isinstance(earn_date, str):
                try: earn_date = list(earn_date)[0]
                except: earn_date = None
            if earn_date:
                try:
                    ed = earn_date.date() if hasattr(earn_date,'date') else pd.to_datetime(str(earn_date)).date()
                    days_left = max((ed - datetime.today().date()).days, 0)
                    st.markdown(f"""<div class='neon-card' style='min-height:90px'>
                      <div class='card-title'>📅 UPCOMING EARNINGS</div>
                      <div style='display:flex;gap:10px;margin-top:14px;align-items:center'>
                        <div style='background:rgba(0,212,255,0.1);border:1px solid rgba(0,212,255,0.3);
                             border-radius:12px;padding:10px 10px;text-align:center;flex:1'>
                          <div style='font-family:Orbitron,monospace;font-size:0.82rem;color:#00d4ff;font-weight:700'>{ed.strftime('%d %b %Y')}</div>
                          <div style='font-size:0.62rem;color:#64748b;margin-top:3px'>DATE (IST)</div>
                        </div>
                        <div style='background:rgba(168,85,247,0.1);border:1px solid rgba(168,85,247,0.3);
                             border-radius:12px;padding:10px 14px;text-align:center'>
                          <div style='font-family:Orbitron,monospace;font-size:1.5rem;color:#a855f7;font-weight:700'>{days_left}</div>
                          <div style='font-size:0.62rem;color:#64748b;margin-top:3px'>DAYS</div>
                        </div>
                      </div>
                    </div>""", unsafe_allow_html=True)
                except:
                    st.markdown('<div class="neon-card"><div class="card-title">📅 UPCOMING EARNINGS</div><div style="color:#64748b;margin-top:8px">Date unavailable</div></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="neon-card" style="min-height:90px"><div class="card-title">📅 UPCOMING EARNINGS</div><div style="color:#64748b;margin-top:10px;font-size:0.85rem">Not yet scheduled</div></div>', unsafe_allow_html=True)

            # Card 2: Forecast
            fwd_eps   = einfo.get('forwardEps')
            trail_eps = einfo.get('trailingEps')
            rev_ttm   = einfo.get('totalRevenue')
            rev_qg    = einfo.get('revenueGrowth')
            st.markdown(f"""<div class='neon-card' style='min-height:90px'>
              <div class='card-title'>🔭 FORECAST</div>
              <div style='margin-top:8px'>
                <div style='display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px'>
                  <div>
                    <div style='font-size:0.72rem;color:#64748b;font-weight:600'>Consensus EPS</div>
                    <div style='font-size:0.66rem;color:#475569'>Last year's EPS {safe_format(trail_eps)}</div>
                  </div>
                  <div style='font-family:Orbitron,monospace;font-size:1.3rem;color:#00d4ff;font-weight:700'>{safe_format(fwd_eps) if fwd_eps else "N/A"}</div>
                </div>
                <div style='height:1px;background:rgba(255,255,255,0.06)'></div>
                <div style='display:flex;justify-content:space-between;align-items:flex-start;margin-top:10px'>
                  <div>
                    <div style='font-size:0.72rem;color:#64748b;font-weight:600'>Consensus Revenue</div>
                    <div style='font-size:0.66rem;color:#475569'>YoY: {f"{rev_qg*100:+.1f}%" if rev_qg else "N/A"}</div>
                  </div>
                  <div style='font-family:Orbitron,monospace;font-size:1.0rem;color:#a855f7;font-weight:700'>{format_large_number(rev_ttm) if rev_ttm else "N/A"}</div>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)

            # Card 3: Performance
            cur_p = einfo.get('currentPrice') or float(data['Close'].squeeze().iloc[-1])
            perf_list = [('5 day','5d'),('1 month','1mo'),('Since last e...','6mo'),('6 month','6mo'),('1 year','1y')]
            computed = []
            for lbl, period in perf_list:
                try:
                    hh = yf.Ticker(sym_key).history(period=period)
                    if len(hh)>=2:
                        c0=float(hh['Close'].squeeze().iloc[0]); c1=float(hh['Close'].squeeze().iloc[-1])
                        pct=(c1-c0)/c0*100
                    else: pct=0.0
                except: pct=0.0
                computed.append((lbl, pct))
            max_abs = max(abs(p) for _,p in computed) or 1
            bars_html=""
            for lbl,pct in computed:
                col='#00ff88' if pct>=0 else '#ff3860'
                bw=max(int(abs(pct)/max_abs*85),3)
                bars_html+=f"""<div style='display:flex;align-items:center;gap:8px;margin-bottom:5px'>
                  <div style='width:68px;font-size:0.7rem;color:#94a3b8;flex-shrink:0'>{lbl}</div>
                  <div style='width:{bw}px;height:6px;background:{col};border-radius:3px;min-width:3px'></div>
                  <div style='font-size:0.75rem;color:{col};font-weight:600'>{pct:+.2f}%</div>
                </div>"""
            st.markdown(f"""<div class='neon-card' style='min-height:90px'>
              <div class='card-title'>📈 PERFORMANCE</div>
              <div style='margin-top:6px'>{bars_html}</div>
            </div>""", unsafe_allow_html=True)

        # RIGHT COLUMN: Analyst Recommendation
        with right_col:
            rec   = einfo.get('recommendationKey','')
            n_an  = int(einfo.get('numberOfAnalystOpinions',0) or 0)
            s_buy = int(einfo.get('strongBuy',0) or 0)
            n_buy = int(einfo.get('buy',0) or 0)
            n_hld = int(einfo.get('hold',0) or 0)
            n_sel = int(einfo.get('sell',0) or 0)
            s_sel = int(einfo.get('strongSell',0) or 0)
            pt    = einfo.get('targetMeanPrice')
            pt_lo = einfo.get('targetLowPrice')
            pt_hi = einfo.get('targetHighPrice')
            st.markdown("<div class='neon-card' style='padding:12px;text-align:center;height:100%'>", unsafe_allow_html=True)
            st.markdown("<div class='card-title'>📊 ANALYST RECOMMENDATION</div>", unsafe_allow_html=True)
            if rec:
                g_fig,g_label,g_col = make_analyst_gauge(rec,num_analysts=n_an,
                    strong_buy=s_buy,buy=n_buy,hold=n_hld,sell=n_sel,strong_sell=s_sel)
                st.plotly_chart(g_fig, use_container_width=True, config={'displayModeBar':False, 'staticPlot':True}, key="earnings_analyst_gauge")
                total_r = s_buy+n_buy+n_hld+n_sel+s_sel or 1
                for lbl,cnt,clr in [('Strong Buy',s_buy,'#00ff88'),('Buy',n_buy,'#4ade80'),
                                     ('Hold',n_hld,'#ffd700'),('Sell',n_sel,'#f97316'),('Strong Sell',s_sel,'#ff3860')]:
                    bw=max(int(cnt/total_r*110),0)
                    st.markdown(f"""<div style='display:flex;align-items:center;gap:6px;margin-bottom:3px'>
                      <div style='width:72px;font-size:0.7rem;color:#94a3b8'>{lbl}</div>
                      <div style='width:{bw}px;height:5px;background:{clr};border-radius:3px;min-width:2px'></div>
                      <div style='font-size:0.73rem;color:{clr};font-weight:600'>{cnt}</div>
                    </div>""", unsafe_allow_html=True)
                if pt:
                    st.markdown(f"""<div style='margin-top:8px;padding-top:8px;border-top:1px solid rgba(255,255,255,0.07)'>
                      <div style='display:flex;justify-content:space-between'>
                        <span style='font-size:0.7rem;color:#64748b'>12 Month Price Target</span>
                        <span style='font-size:0.8rem;color:#00d4ff;font-weight:700'>₹{float(pt):,.2f}</span>
                      </div>""", unsafe_allow_html=True)
                    if pt_lo and pt_hi:
                        st.markdown(f"<div style='font-size:0.68rem;color:#475569'>Range: ₹{float(pt_lo):,.0f} – ₹{float(pt_hi):,.0f}</div>", unsafe_allow_html=True)
                    ind = rec.replace('strongBuy','Buy').replace('strongSell','Sell').title()
                    st.markdown(f"""<div style='display:flex;justify-content:space-between;margin-top:4px'>
                      <span style='font-size:0.7rem;color:#64748b'>Industry Recommendation</span>
                      <span style='font-size:0.75rem;color:#00ff88;font-weight:600'>{ind}</span>
                    </div></div>""", unsafe_allow_html=True)
            else:
                st.markdown("<div style='color:#64748b;font-size:0.85rem;margin-top:8px;padding:12px;border-radius:12px;background:rgba(88,166,255,0.05)'>No analyst ratings available for this stock</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")

        # ── ROW 2: EPS chart + Earnings History ──────────────────────
        if not (isinstance(ehist, pd.DataFrame) and ehist.empty) and ehist is not None and len(ehist)>0:
            ec1, ec2 = st.columns([1.3, 1])
            with ec1:
                st.markdown("##### 📉 Earnings Per Share (EPS)")
                try:
                    ep = ehist.copy()
                    cmap={}
                    for c in ep.columns:
                        cl=str(c).lower()
                        if 'actual' in cl or 'reported' in cl: cmap[c]='Reported EPS'
                        elif 'estimate' in cl or 'forecast' in cl: cmap[c]='Forecast EPS'
                    ep=ep.rename(columns=cmap)
                    fig_eps=go.Figure()
                    if 'Forecast EPS' in ep.columns:
                        fig_eps.add_trace(go.Bar(x=ep.index.astype(str),y=ep['Forecast EPS'],
                            name='Forecast EPS',marker_color='rgba(0,212,255,0.55)',
                            marker_line_color='#00d4ff',marker_line_width=1.2))
                    if 'Reported EPS' in ep.columns:
                        fig_eps.add_trace(go.Bar(x=ep.index.astype(str),y=ep['Reported EPS'],
                            name='Reported EPS',marker_color='rgba(0,255,136,0.65)',
                            marker_line_color='#00ff88',marker_line_width=1.2))
                    fig_eps.update_layout(**pl(height=400,title='EPS — Forecast vs Reported',
                                               barmode='group',xaxis_title='Quarter',yaxis_title='EPS (₹)'))
                    st.plotly_chart(fig_eps, use_container_width=True)
                except Exception as ex:
                    st.info(f"EPS chart unavailable: {ex}")

            with ec2:
                st.markdown("##### 📋 Earnings History")
                try:
                    dh=ehist.copy(); cmap2={}
                    for c in dh.columns:
                        cl=str(c).lower()
                        if 'actual' in cl or 'reported' in cl: cmap2[c]='Reported'
                        elif 'estimate' in cl: cmap2[c]='Forecast'
                        elif 'surprise' in cl and '%' not in str(c): cmap2[c]='Surprise%'
                    dh=dh.rename(columns=cmap2); dh.index=dh.index.astype(str)
                    disp_rows=[]
                    for date_str,row in dh.iterrows():
                        fc=row.get('Forecast',None); rpt=row.get('Reported',None); sp=row.get('Surprise%',None)
                        if sp is not None:
                            try:
                                sp_f=float(sp)*100 if abs(float(sp))<10 else float(sp)
                                sc='#00ff88' if sp_f>=0 else '#ff3860'
                                sp_html=f"<span style='color:{sc};font-weight:600'>{sp_f:+.2f}%</span>"
                            except: sp_html='-'
                        else: sp_html='-'
                        if fc is not None and rpt is not None:
                            try: fc_rpt=f"{float(fc):.2f} / <span style='color:#00d4ff'>{float(rpt):.2f}</span>"
                            except: fc_rpt=str(fc)
                        else: fc_rpt=safe_format(fc) if fc is not None else '-'
                        disp_rows.append({'Date':date_str[:10],'Forecast / Reported':fc_rpt,'Surprise':sp_html})
                    if disp_rows:
                        st.markdown(pd.DataFrame(disp_rows).to_html(escape=False,index=False,classes='html-table'), unsafe_allow_html=True)
                    else: st.info("No earnings history rows available.")
                except Exception as ex:
                    st.info(f"History error: {ex}")
            st.markdown("---")

        # ── ROW 3: Revenue & Profit chart ────────────────────────────
        if isinstance(income_q, pd.DataFrame) and not income_q.empty:
            st.markdown("##### 💰 Quarterly Revenue & Net Profit")
            try:
                rev_row=profit_row=None
                for idx in income_q.index:
                    il=str(idx).lower()
                    if 'total revenue' in il: rev_row=idx
                    if 'net income' in il and profit_row is None: profit_row=idx
                fig_rev=go.Figure()
                if rev_row is not None:
                    rv=income_q.loc[rev_row].dropna()
                    fig_rev.add_trace(go.Bar(x=[str(c)[:10] for c in rv.index],y=rv.values/1e7,
                        name='Revenue (₹ Cr)',marker_color='rgba(0,212,255,0.55)',
                        marker_line_color='#00d4ff',marker_line_width=1))
                if profit_row is not None:
                    pv=income_q.loc[profit_row].dropna()
                    clrs=['#00ff88' if v>=0 else '#ff3860' for v in pv.values]
                    fig_rev.add_trace(go.Bar(x=[str(c)[:10] for c in pv.index],y=pv.values/1e7,
                        name='Net Profit (₹ Cr)',marker_color=clrs))
                fig_rev.update_layout(**pl(height=340,title='Revenue & Profit (₹ Crores)',
                                           barmode='group',yaxis_title='₹ Crores'))
                st.plotly_chart(fig_rev, use_container_width=True)
            except Exception as ex:
                st.info(f"Revenue chart unavailable: {ex}")
            st.markdown("---")

        # ── ROW 4: Peer comparison ────────────────────────────────────
        if peers:
            st.markdown("##### 🏢 Earnings From Related Companies")
            with st.spinner("Fetching peer data..."):
                peer_rows_data = get_peer_earnings(peers)
            if peer_rows_data:
                rep_t, fore_t = st.tabs(["📋 Reported","🔭 Forecast"])
                with rep_t:
                    tbl=[]
                    for p in peer_rows_data:
                        sp=p.get('surprise_pct')
                        col='#00ff88' if sp and sp>=0 else '#ff3860'
                        sp_html=f"<span style='color:{col};font-weight:700'>{sp:+.2f}%</span>" if sp is not None else "<span style='color:#64748b'>-</span>"
                        tbl.append({'Company':f"<b>{p['name']}</b><br><span style='font-size:0.7rem;color:#64748b'>{p['sector']}</span>",
                                    'EPS':f"{float(p['eps']):.4f}" if p.get('eps') else '-',
                                    'EPS Surprise%':sp_html,'Date':p.get('date') or '-'})
                    if tbl: st.markdown(pd.DataFrame(tbl).to_html(escape=False,index=False,classes='html-table'), unsafe_allow_html=True)
                with fore_t:
                    frows=[]
                    for p in peer_rows_data:
                        try:
                            fwd=yf.Ticker(p['sym']).info.get('forwardEps')
                            frows.append({'Company':p['name'],'Forward EPS':safe_format(fwd) if fwd else 'N/A'})
                        except: pass
                    if frows: st.dataframe(pd.DataFrame(frows),use_container_width=True,hide_index=True)
            else: st.info("Peer earnings data unavailable.")
        else: st.info("No peer companies identified.")

    show_disclaimer()
# ══════════════════════════════════════════════════════════════════════
# TAB — PAPER TRADING (Zerodha-style Dashboard)
# ══════════════════════════════════════════════════════════════════════
with tab_paper_trading:
    if 'trader' not in st.session_state:
        loaded = load_trader()
        st.session_state.trader = loaded if loaded else AdvancedPaperTradingSimulator(100000)
    trader = st.session_state.trader
    cur_price = float(data['Close'].iloc[-1])

    # Get all current prices for holdings
    holdings_prices = {}
    for sym in trader.portfolio.keys():
        if sym == stock_symbol:
            holdings_prices[sym] = cur_price
        else:
            try:
                hist = yf.Ticker(sym).history(period="1d")
                if not hist.empty:
                    holdings_prices[sym] = float(hist['Close'].iloc[-1])
            except:
                holdings_prices[sym] = trader.position_costs.get(sym, 0)
    holdings_prices[stock_symbol] = cur_price

    # Calculate totals
    pm = trader.get_performance_metrics(holdings_prices)
    invested = sum(q * trader.position_costs.get(s, 0) for s, q in trader.portfolio.items() if q > 0)
    current_val = sum(q * holdings_prices.get(s, 0) for s, q in trader.portfolio.items() if q > 0)
    total_pnl = current_val - invested
    day_pnl = total_pnl  # Simplified day P&L

    # ═══════════════════════════════════════════════════════════════════
    # DASHBOARD HEADER - Zerodha Style
    # ═══════════════════════════════════════════════════════════════════
    st.markdown("""
    <style>
    .dashboard-header {
        background: #1e293b;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 20px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3);
    }
    .metric-label {
        font-size: 0.75rem;
        color: #9ca3af;
        margin-bottom: 4px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 500;
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #e5e7eb;
        font-family: 'Inter', sans-serif;
    }
    .metric-change {
        font-size: 0.875rem;
        margin-top: 2px;
    }
    .positive { color: #22c55e; }
    .negative { color: #ef4444; }
    .holdings-table {
        background: #1e293b;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #334155;
    }
    .table-header {
        background: #111827;
        padding: 14px 20px;
        font-size: 0.75rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        font-weight: 600;
        border-bottom: 1px solid #334155;
    }
    .table-row {
        padding: 16px 20px;
        border-bottom: 1px solid rgba(51,65,85,0.5);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .table-row:hover {
        background: rgba(59,130,246,0.05);
    }
    .stock-name {
        font-weight: 600;
        color: #e5e7eb;
        font-size: 0.95rem;
    }
    .stock-qty {
        font-size: 0.75rem;
        color: #6b7280;
        margin-top: 2px;
    }
    .pnl-value {
        font-weight: 600;
    }
    .section-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #e5e7eb;
        margin-bottom: 16px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header Metrics
    col1, col2, col3, col4 = st.columns([2,1,1,1])
    with col1:
        st.markdown(f"""
        <div class="dashboard-header">
            <div style="display:flex;align-items:center;gap:15px;">
                <div style="width:50px;height:50px;background:linear-gradient(135deg,#6366f1,#8b5cf6);border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:1.5rem;">👤</div>
                <div>
                    <div style="font-size:0.875rem;color:#94a3b8;">Portfolio Value</div>
                    <div style="font-size:1.75rem;font-weight:700;color:#f8fafc;">₹{pm['current_value']:,.2f}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        pnl_class = "positive" if total_pnl >= 0 else "negative"
        st.markdown(f"""
        <div class="dashboard-header" style="text-align:center;">
            <div class="metric-label">P&L</div>
            <div class="metric-value {pnl_class}">₹{total_pnl:+,.2f}</div>
            <div class="metric-change {pnl_class}">{pm['returns_pct']:+.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="dashboard-header" style="text-align:center;">
            <div class="metric-label">Invested</div>
            <div class="metric-value">₹{invested:,.2f}</div>
            <div class="metric-change" style="color:#64748b;">{len(trader.portfolio)} stocks</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="dashboard-header" style="text-align:center;">
            <div class="metric-label">Available Cash</div>
            <div class="metric-value">₹{trader.cash:,.2f}</div>
            <div class="metric-change" style="color:#64748b;">{pm['win_rate']:.0f}% win rate</div>
        </div>
        """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════
    # TRADING PANEL + HOLDINGS
    # ═══════════════════════════════════════════════════════════════════
    trade_col, holdings_col = st.columns([1, 2])

    with trade_col:
        st.markdown('<div class="section-title">Quick Trade</div>', unsafe_allow_html=True)

        with st.container():
            st.markdown(f"""
            <div style="background:rgba(15,23,42,0.6);border-radius:12px;padding:16px;border:1px solid rgba(255,255,255,0.06);">
                <div style="font-size:0.75rem;color:#64748b;margin-bottom:8px;">Selected Stock</div>
                <div style="font-size:1.1rem;font-weight:600;color:#f1f5f9;">{stock_symbol}</div>
                <div style="font-size:1.5rem;font-weight:700;color:#00d4ff;margin:8px 0;">₹{cur_price:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)

            qty = st.number_input("Quantity", 1, 10000, 10, key="pt_qty")

            c1, c2 = st.columns(2)
            with c1:
                if st.button("BUY", use_container_width=True, type="primary"):
                    ok, msg = trader.buy(stock_symbol, cur_price, qty, 0.3)
                    if ok:
                        save_trader(trader)
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
            with c2:
                if st.button("SELL", use_container_width=True):
                    ok, msg = trader.sell(stock_symbol, cur_price, qty)
                    if ok:
                        save_trader(trader)
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

            # Advanced orders
            with st.expander("Advanced Orders"):
                sl_pct = st.slider("Stop Loss %", 0.5, 10.0, 2.0, 0.5)
                tp_pct = st.slider("Take Profit %", 1.0, 20.0, 5.0, 0.5)
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Set SL", use_container_width=True):
                        msg = trader.add_stop_loss(stock_symbol, qty, cur_price, sl_pct)
                        st.info(msg)
                with c2:
                    if st.button("Set TP", use_container_width=True):
                        msg = trader.add_take_profit(stock_symbol, qty, cur_price, tp_pct)
                        st.info(msg)

            if st.button("🔄 Reset Portfolio", use_container_width=True):
                st.session_state.trader = AdvancedPaperTradingSimulator(100000)
                save_trader(st.session_state.trader)
                st.success("Portfolio reset!")
                st.rerun()

    with holdings_col:
        st.markdown('<div class="section-title">Holdings</div>', unsafe_allow_html=True)

        if trader.portfolio and any(q > 0 for q in trader.portfolio.values()):
            # Table header
            st.markdown("""
            <div class="holdings-table">
                <div class="table-header" style="display:flex;justify-content:space-between;">
                    <div style="flex:2;">Instrument</div>
                    <div style="flex:1;text-align:right;">Qty</div>
                    <div style="flex:1;text-align:right;">Avg</div>
                    <div style="flex:1;text-align:right;">LTP</div>
                    <div style="flex:1;text-align:right;">P&L</div>
                    <div style="flex:1;text-align:right;">Chg%</div>
                </div>
            """, unsafe_allow_html=True)

            for sym, qty in trader.portfolio.items():
                if qty > 0:
                    ltp = holdings_prices.get(sym, 0)
                    avg = trader.position_costs.get(sym, ltp)
                    invested_pos = qty * avg
                    current_pos = qty * ltp
                    pnl = current_pos - invested_pos
                    pnl_pct = (pnl / invested_pos * 100) if invested_pos > 0 else 0
                    pnl_class = "positive" if pnl >= 0 else "negative"

                    st.markdown(f"""
                    <div class="table-row" style="display:flex;align-items:center;">
                        <div style="flex:2;">
                            <div class="stock-name">{sym.replace('.NS','')}</div>
                            <div class="stock-qty">NSE · EQ</div>
                        </div>
                        <div style="flex:1;text-align:right;">{qty}</div>
                        <div style="flex:1;text-align:right;">₹{avg:,.2f}</div>
                        <div style="flex:1;text-align:right;">₹{ltp:,.2f}</div>
                        <div style="flex:1;text-align:right;" class="pnl-value {pnl_class}">₹{pnl:+,.2f}</div>
                        <div style="flex:1;text-align:right;" class="{pnl_class}">{pnl_pct:+.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

            # Allocation pie chart
            alloc = trader.get_portfolio_allocations(holdings_prices)
            if alloc:
                col1, col2 = st.columns([3, 1])
                with col2:
                    fig_alloc = go.Figure(go.Pie(
                        labels=list(alloc.keys()),
                        values=list(alloc.values()),
                        hole=0.65,
                        marker=dict(colors=['#6366f1', '#8b5cf6', '#06b6d4', '#10b981', '#f59e0b']),
                        textinfo='none'
                    ))
                    fig_alloc.update_layout(
                        showlegend=False,
                        margin=dict(t=0,b=0,l=0,r=0),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        height=150
                    )
                    st.plotly_chart(fig_alloc, use_container_width=True)
        else:
            st.markdown("""
            <div style="background:rgba(15,23,42,0.4);border-radius:12px;padding:40px;text-align:center;">
                <div style="font-size:3rem;margin-bottom:10px;">📊</div>
                <div style="color:#64748b;font-size:1rem;">No holdings yet</div>
                <div style="color:#94a3b8;font-size:0.8rem;margin-top:8px;">Start trading to build your portfolio</div>
            </div>
            """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════
    # RECENT TRADES & ORDERS
    # ═══════════════════════════════════════════════════════════════════
    st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)
    trades_col, orders_col = st.columns(2)

    with trades_col:
        st.markdown('<div class="section-title">Recent Trades</div>', unsafe_allow_html=True)
        if trader.trades_log:
            recent = trader.trades_log[-10:][::-1]  # Last 10, reversed
            for trade in recent:
                action_color = "#10b981" if trade['Action'] == 'BUY' else "#ef4444"
                st.markdown(f"""
                <div style="background:rgba(15,23,42,0.5);border-radius:12px;padding:12px 16px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;">
                    <div>
                        <span style="background:{action_color};color:white;font-size:0.7rem;padding:2px 8px;border-radius:12px;margin-right:8px;">{trade['Action']}</span>
                        <span style="font-weight:500;">{trade['Symbol'].replace('.NS','')}</span>
                        <div style="font-size:0.75rem;color:#64748b;margin-top:4px;">{trade['Date']}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-weight:600;">{trade['Total']}</div>
                        <div style="font-size:0.75rem;color:#64748b;">{trade['Quantity']} @ {trade['Price']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#64748b;font-size:0.875rem;">No trades yet</div>', unsafe_allow_html=True)

    with orders_col:
        st.markdown('<div class="section-title">Active Orders</div>', unsafe_allow_html=True)
        if trader.active_orders:
            for order in trader.active_orders:
                order_type = order.get('type', 'unknown')
                trigger = order.get('stop_price', order.get('tp_price', 0))
                st.markdown(f"""
                <div style="background:rgba(15,23,42,0.5);border-radius:12px;padding:12px 16px;margin-bottom:8px;">
                    <div style="display:flex;justify-content:space-between;">
                        <span style="font-weight:500;">{order['symbol'].replace('.NS','')}</span>
                        <span style="font-size:0.75rem;color:#64748b;">{order_type.replace('_',' ').title()}</span>
                    </div>
                    <div style="font-size:0.75rem;color:#94a3b8;margin-top:4px;">
                        Qty: {order['quantity']} · Trigger: ₹{trigger:.2f}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#64748b;font-size:0.875rem;">No active orders</div>', unsafe_allow_html=True)

    show_disclaimer()


# ══════════════════════════════════════════════════════════════════════
# TAB 10 — COMPARE
# ══════════════════════════════════════════════════════════════════════
with tab_comparison:
    st.markdown("#### ⚖️ Stock Comparison")
    c1,c2,c3 = st.columns(3)
    s1 = c1.selectbox("Stock 1", [None]+list(NSE_STOCKS.keys()), key="cmp1")
    s2 = c2.selectbox("Stock 2", [None]+list(NSE_STOCKS.keys()), key="cmp2")
    s3 = c3.selectbox("Stock 3", [None]+list(NSE_STOCKS.keys()), key="cmp3")
    sel_cmp = [s for s in [s1,s2,s3] if s]

    if sel_cmp:
        with st.spinner("Fetching comparison data..."):
            cdata, cinfo = get_comparison_data(sel_cmp)

        if cdata and cinfo:
            st.markdown("#### Overview")
            rows_overview = []
            for s in sel_cmp:
                if not cinfo or s not in cinfo: continue
                inf = cinfo[s]
                if inf is None: continue
                curr_p = inf.get('currentPrice', 0) or inf.get('regularMarketPrice', 0)
                prev_c = inf.get('previousClose', 0)
                chg = curr_p - prev_c if curr_p and prev_c else 0
                chg_pct = (chg / prev_c * 100) if prev_c else 0
                chg_str = f"{chg:+.2f} ({chg_pct:+.2f}%)" if chg else "N/A"

                rows_overview.append({
                    'Stock': s,
                    'Price': f"₹{curr_p:,.2f}" if curr_p else "N/A",
                    'Change': chg_str,
                    'Market Cap': format_large_number(inf.get('marketCap')),
                    'Sector': inf.get('sector', 'N/A'),
                    'Industry': inf.get('industry', 'N/A')
                })
            st.dataframe(pd.DataFrame(rows_overview), use_container_width=True, hide_index=True)

            # Valuation Metrics
            st.markdown("#### Valuation")
            rows_val = []
            for s in sel_cmp:
                if not cinfo or s not in cinfo: continue
                inf = cinfo[s]
                eps = inf.get('trailingEps') or inf.get('forwardEps', 0)
                rows_val.append({
                    'Stock': s,
                    'P/E (TTM)': safe_format(inf.get('trailingPE')),
                    'P/E (Forward)': safe_format(inf.get('forwardPE')),
                    'P/B': safe_format(inf.get('priceToBook')),
                    'P/S': safe_format(inf.get('priceToSalesTrailing12Months')),
                    'PEG Ratio': safe_format(inf.get('pegRatio')),
                    'EPS': f"₹{eps:.2f}" if eps else "N/A"
                })
            st.dataframe(pd.DataFrame(rows_val), use_container_width=True, hide_index=True)

            # Trading Information
            st.markdown("#### Trading Information")
            rows_trade = []
            for s in sel_cmp:
                if not cinfo or s not in cinfo: continue
                inf = cinfo[s]
                if inf is None: continue
                h = cdata.get(s, pd.DataFrame()) if cdata else pd.DataFrame()
                vol_52wk = inf.get('fiftyTwoWeekRange', 'N/A')
                avg_vol = inf.get('averageVolume', 0)
                rows_trade.append({
                    'Stock': s,
                    'Day High': safe_format(inf.get('dayHigh')),
                    'Day Low': safe_format(inf.get('dayLow')),
                    '52W High': safe_format(inf.get('fiftyTwoWeekHigh')),
                    '52W Low': safe_format(inf.get('fiftyTwoWeekLow')),
                    'Volume': format_large_number(inf.get('volume')),
                    'Avg Volume': format_large_number(avg_vol),
                    'Beta': safe_format(inf.get('beta'))
                })
            st.dataframe(pd.DataFrame(rows_trade), use_container_width=True, hide_index=True)

            # Returns & Dividends
            st.markdown("#### Returns & Dividends")
            rows_ret = []
            for s in sel_cmp:
                if not cinfo or s not in cinfo: continue
                inf = cinfo[s]; h = cdata.get(s, pd.DataFrame())
                if not h.empty and len(h) > 1:
                    close = h['Close'].squeeze()
                    yr_ret = float((close.iloc[-1] - close.iloc[0]) / close.iloc[0] * 100)
                    # Calculate 6M return
                    mid_idx = len(close) // 2
                    sixm_ret = float((close.iloc[-1] - close.iloc[mid_idx]) / close.iloc[mid_idx] * 100)
                else:
                    yr_ret = 0.0; sixm_ret = 0.0

                div_yield = float(inf.get('dividendYield') or 0)
                rows_ret.append({
                    'Stock': s,
                    '1Y Return': f'{yr_ret:+.2f}%',
                    '6M Return': f'{sixm_ret:+.2f}%',
                    'Div Yield': f'{div_yield*100:.2f}%' if div_yield else "N/A",
                    'Ex-Div Date': (
    pd.to_datetime(inf.get('exDividendDate'), unit='s').strftime('%Y-%m-%d')
    if inf.get('exDividendDate') else 'N/A'
),
                    'Payout Ratio': safe_format(inf.get('payoutRatio'))
                })
            st.dataframe(pd.DataFrame(rows_ret), use_container_width=True, hide_index=True)

            # Financial Health
            st.markdown("#### Financial Health")
            rows_fin = []
            for s in sel_cmp:
                if not cinfo or s not in cinfo: continue
                inf = cinfo[s]
                rows_fin.append({
                    'Stock': s,
                    'Revenue (TTM)': format_large_number(inf.get('totalRevenue')),
                    'Revenue Growth': safe_format(inf.get('revenueGrowth')),
                    'Profit Margin': safe_format(inf.get('profitMargins')),
                    'ROE': safe_format(inf.get('returnOnEquity')),
                    'ROA': safe_format(inf.get('returnOnAssets')),
                    'Debt/Equity': safe_format(inf.get('debtToEquity'))
                })
            st.dataframe(pd.DataFrame(rows_fin), use_container_width=True, hide_index=True)
    else:
        st.info("Select at least one stock to compare.")
    show_disclaimer()


# ══════════════════════════════════════════════════════════════════════
# TAB 11 — CALCULATOR
# ══════════════════════════════════════════════════════════════════════
with tab_calculator:
    mode = st.radio("Calculator", ["Historical Return","Hypothetical Growth"], horizontal=True)

    if mode == "Historical Return":
        st.markdown("#### 📈 Historical Stock Return Calculator")
        c1,c2 = st.columns([1,1])
        with c1:
            sel_calc = st.selectbox("Stock", list(NSE_STOCKS.keys()), format_func=lambda x:f"{x} ({NSE_STOCKS[x]})")
            inv_amt  = st.slider("Investment (₹)", 1000, 1000000, 50000, 1000)
            period   = st.radio("Period", ["1W","1M","6M","1Y","3Y"], horizontal=True, index=3)
        pm = {"1W":"5d","1M":"1mo","6M":"6mo","1Y":"1y","3Y":"3y"}
        try:
            h = load_ohlcv_from_lakehouse(NSE_STOCKS[sel_calc], use_athena=use_athena) if LAKEHOUSE_AVAILABLE else pd.DataFrame()
            if not h.empty:
                days_map = {"1W": 7, "1M": 30, "6M": 182, "1Y": 365, "3Y": 1095}
                cutoff = h.index.max() - pd.Timedelta(days=days_map[period])
                h = h[h.index >= cutoff]
            else:
                h = yf.download(NSE_STOCKS[sel_calc], period=pm[period], progress=False)
            if not h.empty and len(h)>1:
                ip=float(h['Close'].iloc[0]); fp=float(h['Close'].iloc[-1])
                fv=(inv_amt/ip)*fp; ret=fv-inv_amt; rp=(ret/inv_amt)*100
            else: fv=inv_amt; ret=0; rp=0
        except: fv=inv_amt; ret=0; rp=0
        with c2:
            fig_d = go.Figure(go.Pie(values=[inv_amt, max(0, ret)], labels=['Investment', 'Returns'], hole=0.65, marker=dict(colors=['#1e293b', '#00ff88']), textinfo='none'))
            fig_d.update_layout(**pl(height=260, annotations=[dict(text=f"₹{fv:,.0f}", x=0.5, y=0.5, font_size=18, showarrow=False, font_color='#e2e8f0')]))
            st.plotly_chart(fig_d, use_container_width=True)
            c = "green" if rp >= 0 else "red"
            st.markdown(f"<div style='text-align:center;color:{c};font-size:1.3rem;font-weight:700'>{rp:+.2f}%<br><span style='font-size:0.9rem'>₹{ret:+,.2f}</span></div>", unsafe_allow_html=True)
    else:
        st.markdown("#### 💰 Compound Growth Calculator")
        c1,c2 = st.columns([1,1])
        with c1:
            init = st.number_input("Initial (₹)", 1000.0, 10e6, 50000.0, 1000.0)
            rate = st.number_input("Annual Growth %", 1.0, 100.0, 12.0, 0.5)
            yrs  = st.number_input("Years", 1, 50, 10)
            sip  = st.number_input("Monthly SIP (₹)", 0.0, 100000.0, 0.0, 500.0)
        fv = init*(1+rate/100)**yrs
        for m in range(1, yrs*12+1):
            fv += sip*(1+rate/100/12)**(yrs*12-m)
        profit = fv - init - sip*yrs*12
        with c2:
            invested = init + sip*yrs*12
            fig_d = go.Figure(go.Pie(values=[invested, max(0, profit)], labels=['Invested', 'Growth'], hole=0.65, marker=dict(colors=['#1e293b', '#00d4ff']), textinfo='none'))
            fig_d.update_layout(**pl(height=260, annotations=[dict(text=f"₹{fv:,.0f}", x=0.5, y=0.5, font_size=18, showarrow=False, font_color='#e2e8f0')]))
            st.plotly_chart(fig_d, use_container_width=True)
            st.metric("Future Value", f"₹{fv:,.2f}", f"Profit: ₹{profit:+,.2f}")
    show_disclaimer()


# ══════════════════════════════════════════════════════════════════════
# TAB 12 — MARKET UPDATE
# ══════════════════════════════════════════════════════════════════════
with tab_market_update:
    st.markdown("#### 🌍 Live Market Dashboard")
    MOVERS = ['RELIANCE.NS','TCS.NS','HDFCBANK.NS','INFY.NS','ICICIBANK.NS','HINDUNILVR.NS',
              'BHARTIARTL.NS','ITC.NS','SBIN.NS','LT.NS','BAJFINANCE.NS','KOTAKBANK.NS',
              'HCLTECH.NS','AXISBANK.NS','ASIANPAINT.NS','MARUTI.NS','TITAN.NS',
              'SUNPHARMA.NS','ULTRACEMCO.NS','WIPRO.NS','JINDALSTEL.NS','JSWSTEEL.NS']

    mc1, mc2 = st.columns([1, 1.8])
    with mc1:
        t_ind, t_glob = st.tabs(["🇮🇳 Indian","🌐 Global"])
        with t_ind:
            df_i = get_market_indices_data()
            if not df_i.empty: st.markdown(df_i.to_html(escape=False,index=False,classes='html-table'), unsafe_allow_html=True)
            else: st.info("Unavailable")
        with t_glob:
            df_g = get_global_indices_data()
            if not df_g.empty: st.markdown(df_g.to_html(escape=False,index=False,classes='html-table'), unsafe_allow_html=True)
            else: st.info("Unavailable")
    with mc2:
        st.markdown("#### Most Active")
        t_gain, t_lose = st.tabs(["🟢 Gainers","🔴 Losers"])
        with t_gain:
            g,_ = get_top_gainers_losers(MOVERS)
            if not g.empty: st.markdown(g.to_html(escape=False,index=False,classes='html-table'), unsafe_allow_html=True)
            else: st.info("No data")
        with t_lose:
            _,lo = get_top_gainers_losers(MOVERS)
            if not lo.empty: st.markdown(lo.to_html(escape=False,index=False,classes='html-table'), unsafe_allow_html=True)
            else: st.info("No data")

    st.markdown("---")
    st.markdown("#### 🪙 Precious Metals & Forex")
    gold_p,gold_c,gold_pct = get_commodity_forex_data("GC=F")
    usd_p, usd_c, usd_pct  = get_commodity_forex_data("INR=X")
    si_gram,si_kg,si_pct,_  = get_silver_inr()
    TROY = 31.1035
    pm1,pm2,pm3 = st.columns(3)
    with pm1:
        if gold_p and usd_p:
            g24=gold_p/TROY*usd_p; g24_10g=g24*10; g22_10g=g24_10g*(22/24); g18_10g=g24_10g*(18/24)
            col="var(--accent-green)" if (gold_pct or 0)>=0 else "var(--accent-red)"
            st.markdown(f"""<div class='neon-card'>
              <div class='card-title'>🪙 Gold Price (INR)</div>
              <div style='font-family:Orbitron,monospace;font-size:1.3rem;color:#e2e8f0'>₹{g24_10g:,.0f}<span style='font-size:0.7rem;color:#64748b'> /10g</span></div>
              <div style='color:{col};font-size:0.82rem;margin:4px 0'>{(gold_pct or 0):+.2f}% today</div>
              <hr style='border-color:rgba(255,255,255,0.06);margin:6px 0'/>
              <div style='font-size:0.78rem;color:#94a3b8'>24ct/10g: <b style='color:#e2e8f0'>₹{g24_10g:,.0f}</b></div>
              <div style='font-size:0.78rem;color:#94a3b8'>22ct/10g: <b style='color:#e2e8f0'>₹{g22_10g:,.0f}</b></div>
              <div style='font-size:0.78rem;color:#94a3b8'>18ct/10g: <b style='color:#e2e8f0'>₹{g18_10g:,.0f}</b></div>
              <div style='font-size:0.75rem;color:#64748b'>per gram: ₹{g24:,.1f}</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="neon-card"><div class="card-title">🪙 Gold</div><div>N/A</div></div>', unsafe_allow_html=True)
    with pm2:
        if si_gram and si_kg:
            col="var(--accent-green)" if (si_pct or 0)>=0 else "var(--accent-red)"
            st.markdown(f"""<div class='neon-card'>
              <div class='card-title'>🥈 Silver Price (INR)</div>
              <div style='font-family:Orbitron,monospace;font-size:1.3rem;color:#e2e8f0'>₹{si_kg:,.0f}<span style='font-size:0.7rem;color:#64748b'> /kg</span></div>
              <div style='color:{col};font-size:0.82rem;margin:4px 0'>{(si_pct or 0):+.2f}% today</div>
              <hr style='border-color:rgba(255,255,255,0.06);margin:6px 0'/>
              <div style='font-size:0.78rem;color:#94a3b8'>Per kg: <b style='color:#e2e8f0'>₹{si_kg:,.0f}</b></div>
              <div style='font-size:0.78rem;color:#94a3b8'>Per 100g: <b style='color:#e2e8f0'>₹{si_kg/10:,.1f}</b></div>
              <div style='font-size:0.75rem;color:#64748b'>per gram: ₹{si_gram:,.2f}</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="neon-card"><div class="card-title">🥈 Silver</div><div>N/A</div></div>', unsafe_allow_html=True)
    with pm3:
        if usd_p:
            col="var(--accent-green)" if (usd_pct or 0)>=0 else "var(--accent-red)"
            st.markdown(f"""<div class='neon-card'>
              <div class='card-title'>💵 USD / INR</div>
              <div style='font-family:Orbitron,monospace;font-size:1.3rem;color:#e2e8f0'>₹{usd_p:,.2f}</div>
              <div style='color:{col};font-size:0.82rem;margin:4px 0'>{(usd_c or 0):+.4f} ({(usd_pct or 0):+.2f}%)</div>
              <hr style='border-color:rgba(255,255,255,0.06);margin:6px 0'/>
              <div style='font-size:0.75rem;color:#64748b'>Gold spot: ${(gold_p or 0):,.2f}/oz</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="neon-card"><div class="card-title">💵 USD/INR</div><div>N/A</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 🏭 Sector Performance")
    with st.spinner("Loading sectors..."):
        sec_df = get_sector_performance()
    if not sec_df.empty:
        st.markdown(sec_df.to_html(escape=False,index=False,classes='html-table'), unsafe_allow_html=True)
    else: st.info("Sector data unavailable.")

    st.markdown("---")
    st.markdown("#### 📐 52-Week Highs & Lows")
    with st.spinner("Scanning 52-week range..."):
        nh_df, nl_df = get_52week_data({k:v for k,v in NSE_STOCKS.items()}, top_n=6)
    wh1, wh2 = st.columns(2)
    with wh1:
        st.markdown("**🔼 Near 52-Week High**")
        if not nh_df.empty:
            high_table = nh_df[["Stock", "Price", "52W High", "From High"]]
            st.markdown(
                f"<div class='html-table-wrap'>{high_table.to_html(escape=False, index=False, classes='html-table')}</div>",
                unsafe_allow_html=True,
            )
        else: st.info("No data")
    with wh2:
        st.markdown("**🔽 Near 52-Week Low**")
        if not nl_df.empty:
            low_table = nl_df[["Stock", "Price", "52W Low", "From Low"]]
            st.markdown(
                f"<div class='html-table-wrap'>{low_table.to_html(escape=False, index=False, classes='html-table')}</div>",
                unsafe_allow_html=True,
            )
        else: st.info("No data")

    st.markdown("---")
    st.markdown("#### 📊 Volume Movers")
    vol_df = get_volume_action_data(MOVERS)
    if not vol_df.empty:
        st.markdown(vol_df.to_html(escape=False,index=False,classes='html-table'), unsafe_allow_html=True)
    else: st.info("No volume data available.")

    show_disclaimer()


# ══════════════════════════════════════════════════════════════════════
# TAB 14 — DATA PIPELINE & LAKEHOUSE OBSERVABILITY
# ══════════════════════════════════════════════════════════════════════
with tab_pipeline:
    st.markdown("#### 🛠️ Data Engineering & Lakehouse Observability")
    st.caption("Medallion Architecture: Bronze (Raw JSON) → Pandera Quality Gate → Silver (Snappy Parquet / AWS Glue & Athena)")

    if not LAKEHOUSE_AVAILABLE:
        st.error("`src.config` or `src.lakehouse_reader` could not be imported. Verify your project structure.")
    else:
        cfg = PipelineConfig()
        raw_files = list(cfg.local_raw_dir.rglob("*.json")) if cfg.local_raw_dir.exists() else []
        pq_files = list(cfg.local_processed_dir.rglob("*.parquet")) if cfg.local_processed_dir.exists() else []
        q_files = list(cfg.local_quarantine_dir.rglob("*.parquet")) if cfg.local_quarantine_dir.exists() else []

        raw_kb = sum(f.stat().st_size for f in raw_files) / 1024
        pq_kb = sum(f.stat().st_size for f in pq_files) / 1024
        savings = (1 - (pq_kb / raw_kb)) * 100 if raw_kb > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Bronze JSON Files", len(raw_files), f"{raw_kb:,.1f} KB Raw")
        c2.metric("Silver Parquet Files", len(pq_files), f"{pq_kb:,.1f} KB Compressed")
        c3.metric("Snappy Storage Savings", f"{savings:.1f}%", "Columnar Compression")
        c4.metric("Quarantined Batches", len(q_files), "Pandera Schema Gate")

        st.markdown("---")
        if pq_files:
            try:
                full_lake = pd.read_parquet(cfg.local_processed_dir)
                st.success(
                    f"✅ Active Lakehouse Dataset: **{len(full_lake):,} validated OHLCV rows** "
                    f"across **{full_lake['ticker'].nunique()} tickers** "
                    f"({pd.to_datetime(full_lake['trade_date']).min().strftime('%Y-%m-%d')} → "
                    f"{pd.to_datetime(full_lake['trade_date']).max().strftime('%Y-%m-%d')})"
                )

                st.markdown("##### 📦 Hive Partition Inventory (`year / month / ticker`)")
                part_df = (
                    full_lake.groupby(["year", "month", "ticker"], observed=True)
                    .agg(
                        rows=("close", "count"),
                        min_date=("trade_date", "min"),
                        max_date=("trade_date", "max"),
                        avg_close=("close", "mean"),
                    )
                    .reset_index()
                    .sort_values(["year", "month", "ticker"], ascending=[False, False, True])
                )
                part_df["min_date"] = pd.to_datetime(part_df["min_date"]).dt.strftime("%Y-%m-%d")
                part_df["max_date"] = pd.to_datetime(part_df["max_date"]).dt.strftime("%Y-%m-%d")
                part_df["avg_close"] = part_df["avg_close"].map(lambda x: f"₹{x:,.2f}")
                st.dataframe(part_df, use_container_width=True, hide_index=True, height=360)

                st.markdown("##### 📊 Row Coverage by Ticker")
                ticker_counts = (
                    full_lake.groupby("ticker", observed=True)["close"]
                    .count()
                    .reset_index(name="Validated Rows")
                    .sort_values("Validated Rows", ascending=True)
                )
                fig_lake = go.Figure(
                    go.Bar(
                        x=ticker_counts["Validated Rows"],
                        y=ticker_counts["ticker"],
                        orientation="h",
                        marker_color="#3fb950",
                    )
                )
                fig_lake.update_layout(**pl(height=360, title="Records per Watchlist Ticker", xaxis_title="Rows"))
                st.plotly_chart(fig_lake, use_container_width=True)
            except Exception as ex:
                st.warning(f"Could not read Parquet partition metadata: {ex}")
        else:
            st.info("No Silver Parquet partitions found yet. Run the ETL with `--local-only` to populate the lakehouse.")

        if q_files:
            with st.expander("⚠️ Pandera Quarantined Records", expanded=False):
                q_df = pd.read_parquet(cfg.local_quarantine_dir)
                st.dataframe(q_df.head(50), use_container_width=True, hide_index=True)

    show_disclaimer()