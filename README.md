# Stock Market Data Engineering & Analytics

An end-to-end **Data Engineering and Quantitative Analytics platform** for NSE-listed equities. This project extracts historical stock market data, validates and transforms OHLCV records, and organizes them into a **Bronze → Silver → Gold Parquet Lakehouse**.

It combines an incremental ETL pipeline, data quality validation using Pandera, Parquet-based storage, analytical data access, and an interactive Streamlit dashboard.

The pipeline primarily supports local Parquet storage, with optional AWS S3, Glue, and Athena integration.

---

## 📌 Project Overview

The platform is designed to demonstrate a practical data engineering workflow using stock market data.

**Key capabilities:**

- Historical OHLCV data extraction using Yahoo Finance.
- Incremental data extraction with per-ticker watermark tracking.
- Data validation using Pandera.
- Duplicate and invalid-record handling.
- Quarantine storage for validation failures.
- Bronze, Silver, and Gold data lakehouse layers.
- Parquet storage with Snappy compression.
- PyArrow-powered analytical data access.
- Interactive stock market analytics dashboard.
- Optional AWS S3, Glue Data Catalog, and Athena integration.
- Automated testing using Pytest.

---

## 🚀 Live Demo

**Try the Stock Market Data Engineering & Analytics Platform:**

[**Open Live App – Stock Market Data Engineering & Analytics Platform**](https://stock-market-data-analytics.streamlit.app/)

---

## 🏗️ Data Pipeline Architecture

![Medallion Architecture](docs/screenshots/mermaid-diagram.png)

### Pandera Data Validation Flow

```text
       Yahoo Finance
             |
             v
    Stock Data Extraction
             |
             v
     Bronze - Raw Archive
             |
             v
     Pandera Validation
             |
        +----+----+
        |         |
        v         v
   Silver Layer  Quarantine
   Parquet Data  Invalid Data
        |
        v
     Gold Layer
 Analytical Datasets
        |
        v
  Lakehouse Reader
        |
   +----+-----+
   |          |
   v          v
Local       Optional AWS
Parquet     S3 / Glue / Athena
   |
   v
Streamlit Dashboard
```

### Architecture Overview

The pipeline follows the **Medallion Architecture** to organize stock market data into progressively refined layers.

- **Data Ingestion:** Extracts historical OHLCV data from Yahoo Finance using Python.
- **Bronze Layer:** Stores raw stock market data for downstream processing.
- **Silver Layer:** Applies Pandera schema validation and stores valid records in compressed Parquet format.
- **Quarantine:** Separates invalid records for inspection and troubleshooting.
- **Gold Layer:** Organizes processed data for analytical consumption.
- **Data Consumption:** Uses the Lakehouse Reader and PyArrow to access local Parquet data for the Streamlit dashboard.
- **Optional Cloud Integration:** Supports AWS S3, Glue Data Catalog, and Athena for cloud-based storage and querying.

**Data Quality:** Invalid records are isolated rather than being treated as validated Silver data.

### Data Flow

1. **Extraction:** Historical stock market data is retrieved from Yahoo Finance.
2. **Bronze:** Raw extracted data is stored for processing.
3. **Transformation:** Data is cleaned and prepared for validation.
4. **Validation:** Pandera checks data types, null values, positive prices, volume constraints, OHLC relationships, and uniqueness.
5. **Quarantine:** Invalid records are separated and stored for inspection.
6. **Silver:** Validated records are stored in Parquet format.
7. **Gold:** Analytics-ready datasets are prepared for downstream analysis.
8. **Consumption:** The lakehouse reader provides data to the Streamlit dashboard through local Parquet or optional AWS integration.

---

## 📸 Project Screenshots

The following screenshots demonstrate the dashboard and its main capabilities.

### 1. Dashboard Overview

![Dashboard Summary](docs/screenshots/01_dashboard_summary_key_metrics.png)

### 2. Interactive Candlestick Chart

![Interactive Candlestick Chart](docs/screenshots/02_interactive_candlestick_chart_ma_rsi_macd_volume.png)

### 3. Technical Indicators

![Technical Indicators](docs/screenshots/03_technical_indicators_rsi_macd_stochastic.png)

### 4. News & Sentiment Analysis

![News Sentiment Analysis](docs/screenshots/04_news_sentiment_vader_analysis.png)

### 5. Paper Trading Portfolio

![Paper Trading Portfolio](docs/screenshots/05_paper_trading_portfolio.png)

### 6. Stock Comparison

![Stock Comparison](docs/screenshots/06_stock_comparison_jsw_vs_tata_steel.png)

### 7. Pipeline Health & Observability

![Pipeline Health](docs/screenshots/07_pipeline_health_lakehouse_observability.png)

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Extraction | Yahoo Finance, yfinance |
| Data Processing | Pandas, NumPy |
| Data Validation | Pandera |
| Storage Format | Apache Parquet |
| Analytical Processing | PyArrow |
| Data Engineering | ETL, Incremental Loading, Watermarks |
| Dashboard | Streamlit |
| Visualization | Plotly |
| News Sentiment | VADER |
| Cloud Integration | AWS S3, Glue, Athena (optional) |
| Testing | Pytest |
| Version Control | Git, GitHub |

---

## 📂 Project Structure

```text
stock-market-data-pipeline/
│
├── .github/
│   └── workflows/
│       └── daily_etl.yml
│
├── data/
│   └── nifty100_symbols.txt
│
├── docs/
│   └── screenshots/
│       ├── 01_dashboard_summary_key_metrics.png
│       ├── 02_interactive_candlestick_chart_ma_rsi_macd_volume.png
│       ├── 03_technical_indicators_rsi_macd_stochastic.png
│       ├── 04_news_sentiment_vader_analysis.png
│       ├── 05_paper_trading_portfolio.png
│       ├── 06_stock_comparison_jsw_vs_tata_steel.png
│       └── 07_pipeline_health_lakehouse_observability.png
│
├── scripts/
│   └── repair_silver.py
│
├── src/
│   ├── app.py
│   ├── config.py
│   ├── dashboard.py
│   ├── fetcher.py
│   ├── gold_layer.py
│   ├── lakehouse_reader.py
│   ├── main.py
│   ├── news.py
│   ├── storage.py
│   └── validator.py
│
├── tests/
│   ├── test_fetcher.py
│   ├── test_lakehouse_reader.py
│   ├── test_news.py
│   └── test_pipeline.py
│
├── .env.example
├── .gitignore
├── .gitattributes
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shubhamyadav-data/Project-2.git
cd Project-2
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create your local `.env` file using the example:

```powershell
Copy-Item .env.example .env
```

Configure AWS-related variables only if using the optional AWS integration.

Never commit credentials, access keys, or private API keys.

---

## 🚀 Running the Data Pipeline

Run the ETL pipeline from the project root:

```powershell
python -m src.main --symbols RELIANCE.NS TCS.NS --start 2024-01-01 --end 2025-01-01
```

The pipeline processes the requested stock symbols and stores the resulting datasets in the configured local data directories.

### Incremental Processing

The pipeline supports incremental extraction using per-ticker watermark tracking.

This helps avoid unnecessary repeated extraction and supports processing new market data.

---

## 🥉 Bronze → 🥈 Silver → 🥇 Gold Lakehouse

### Bronze Layer – Raw Data

Stores extracted stock market data before downstream processing.

### Silver Layer – Validated Data

Stores cleaned and validated OHLCV data in Parquet format.

Features include:

- Schema validation.
- Data type coercion.
- Positive stock price checks.
- Non-negative volume checks.
- OHLC relationship validation.
- Unique ticker and trading date checks.
- Quarantine handling for validation failures.

### Gold Layer – Analytics-Ready Data

Organizes processed datasets for analytical consumption and dashboard use.

---

## 🔍 Data Quality & Validation

The project uses **Pandera** to validate stock market OHLCV datasets.

Validation rules include:

| Validation | Rule |
|---|---|
| Ticker | Required string |
| Trade Date | Required UTC datetime |
| Open | Greater than zero |
| High | Greater than zero |
| Low | Greater than zero |
| Close | Greater than zero |
| Adjusted Close | Greater than zero |
| Volume | Greater than or equal to zero |
| High / Low | High must be greater than or equal to Low |
| OHLC | High and Low must contain Open and Close |
| Uniqueness | Ticker + Trade Date |

When validation fails, invalid records are identified and sent to the quarantine process instead of being treated as valid Silver data.

Implementation:
- `src/validator.py`
- `src/storage.py`

---

## 📊 Interactive Dashboard

Launch the Streamlit application:

```powershell
streamlit run src/app.py
```

The dashboard provides 12 analytical sections:

1. Summary
2. Chart
3. Technicals
4. Fundamentals
5. News & Sentiment
6. Signals
7. Earnings
8. Portfolio / Paper Trading
9. Stock Comparison
10. Calculator
11. Market Overview
12. Pipeline Health

The dashboard provides market visualization, technical analysis, portfolio tracking, comparative analysis, and pipeline observability.

---

## ☁️ Optional AWS Integration

The project includes optional cloud data access components.

| AWS Service | Purpose |
|---|---|
| Amazon S3 | Cloud-based data storage |
| AWS Glue | Data Catalog |
| Amazon Athena | SQL querying over S3 data |

AWS integration requires appropriate AWS credentials, permissions, region configuration, and configured S3 and Glue resources.

**Note:** Local Parquet storage with PyArrow is the primary data access option. AWS Athena is an optional integration and requires separate configuration.

---

## 🧪 Testing

Run the automated test suite:

```powershell
python -m pytest -v
```

The tests cover pipeline functionality, data fetching, lakehouse reading, and news-related functionality.

---

## 🔐 Security & Configuration

- Sensitive environment files are excluded through `.gitignore`.
- `.env.example` provides configuration placeholders.
- AWS credentials should be supplied through a secure local configuration.
- Generated data and temporary files are excluded from version control where configured.

---

## 🎯 Learning Outcomes

This project demonstrates practical implementation of:

- Python-based ETL pipeline development.
- Incremental data extraction.
- Data validation and quality checks.
- Bronze, Silver, and Gold lakehouse architecture.
- Parquet-based analytical storage.
- Data quarantine and error handling.
- PyArrow data access.
- Dashboard development with Streamlit.
- Optional cloud data integration.
- Automated testing and Git-based version control.

---

## 🔮 Future Improvements

- Apache Airflow orchestration.
- Apache Spark / PySpark processing.
- Advanced data quality reporting.
- Expanded cloud-native lakehouse architecture.
- Automated pipeline scheduling and monitoring.
- Additional analytical datasets and reporting.

---

## 👨‍💻 Author

**Shubham Yadav**

Data Engineering | Python | SQL | ETL | Data Analytics | Cloud Data Engineering

GitHub: [shubhamyadav-data](https://github.com/shubhamyadav-data)

---

*Built as a hands-on Data Engineering and Analytics portfolio project.*
