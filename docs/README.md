# NSE Equity Medallion Data Lakehouse & Quantitative Analytics Platform

An end-to-end **Data Engineering and Quantitative BI platform** that ingests historical OHLCV market data for NSE-listed equities from Yahoo Finance, applies automated **Pandera** data-quality validation, and organizes the data into **Bronze → Silver → Gold** Apache Parquet layers with incremental extraction and watermark tracking.

The platform supports local analytics through **PyArrow** and optional cloud querying through **AWS Athena and AWS Glue**. A **10-tab Streamlit dashboard** provides historical market analysis, technical indicators, experimental forecasting, news and sentiment, portfolio analysis, and pipeline monitoring.

## Architecture Overview

```mermaid
flowchart LR
    A[Yahoo Finance API] -->|Historical OHLCV Extraction| B[(Bronze Layer: Raw JSON)]
    B --> C{Pandera Schema & Domain Validation}
    C -->|Invalid Records| D[(Quarantine Parquet)]
    C -->|Validated Records| E[(Silver Layer: Hive-Parquet)]
    E -->|Incremental Upsert and Deduplication| F[(Gold Layer: Analytical Marts)]
    E --> G[Per-Ticker Watermark State]
    E --> H[Lakehouse Reader]
    F --> H
    H --> I[10-Tab Streamlit Dashboard]
    H --> J[Local PyArrow Reader]
    H --> K[Optional AWS Athena / Glue]
```

## Data Layers

- **Bronze:** Archives raw Yahoo Finance extraction data.
- **Silver:** Stores validated and cleaned OHLCV data in partitioned Parquet format. The active local Silver directory is `data/processed_repaired/`.
- **Gold:** Produces analytical datasets containing daily returns, SMA-20/50/200, RSI-14, volatility, and trend signals.
- **Quarantine:** Holds records rejected by data-quality validation.
- **Watermarks:** Tracks extraction progress to support incremental per-ticker processing.

## Dashboard

The Streamlit application provides 10 main sections:

1. Fundamentals
2. News & Sentiment
3. Prediction
4. Signals
5. Earnings
6. Portfolio
7. Compare
8. Calculator
9. Market Overview
10. Pipeline Health

Historical OHLCV data is read from local Silver Parquet by default, with optional AWS Athena querying. If local historical data is unavailable, the application can fall back to Yahoo Finance. Live market information and supplementary company data are also retrieved through Yahoo Finance.

Forecasting features are experimental and should not be treated as investment advice. Deep-learning functionality depends on optional TensorFlow and XGBoost installations.

## News and Configuration

Environment variables are loaded through `python-dotenv`. Configure optional services in a local `.env` file using `.env.example` as a reference.

NewsAPI can be enabled with `NEWSAPI_KEY`. The application also supports fallback news sources, including Yahoo Finance news and Google News RSS.

## AWS Integration

AWS is optional. The default ETL workflow operates locally without provisioning cloud resources. With an existing S3 bucket, AWS credentials, and configured Glue resources, the pipeline can optionally upload data to S3 and register the Parquet table for Athena queries.

## Data Quality and Testing

The project includes automated tests for extraction retries, incremental processing, data validation, storage behavior, Gold-layer calculations, news handling, and local/AWS execution options.
s
Run the test suite with:

```powershell
python -m pytest -q
```