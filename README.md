# NSE Stock Market Data Pipeline

An end-to-end **Data Engineering and Quantitative Analytics platform** for NSE-listed equities. The pipeline extracts historical OHLCV market data from Yahoo Finance, validates records with **Pandera**, and organizes the data into a **Bronze -> Silver -> Gold** Parquet lakehouse.

It supports incremental per-ticker extraction, watermark tracking, duplicate handling, data-quality quarantine, and local analytics through **PyArrow**. An optional AWS integration supports S3 storage and querying through AWS Glue and Athena.

A **10-tab Streamlit dashboard** provides market analysis, technical indicators, experimental forecasting, news and sentiment, portfolio analysis, and pipeline monitoring.

## Architecture

```text
Yahoo Finance
     |
     v
Bronze - Raw Extraction Archive
     |
     v
Pandera Data Validation
     |                 |
     v                 v
Silver - Parquet     Quarantine
     |
     v
Gold - Analytical Data
     |
     v
Lakehouse Reader
     |
     +---- Local PyArrow
     |
     +---- Optional AWS Athena / Glue
     |
     v
Streamlit Dashboard
```

## Technology Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy, PyArrow
- **Data Quality:** Pandera
- **Storage:** Apache Parquet
- **Incremental Processing:** Per-ticker watermarks
- **Dashboard:** Streamlit and Plotly
- **Market Data:** Yahoo Finance (`yfinance`)
- **Cloud (Optional):** AWS S3, Glue, Athena
- **Testing:** Pytest

## Project Structure

```text
stock-market-data-pipeline/
|
+-- src/
|   +-- app.py
|   +-- main.py
|   +-- config.py
|   +-- fetcher.py
|   +-- validator.py
|   +-- storage.py
|   +-- gold_layer.py
|   +-- lakehouse_reader.py
|   +-- news.py
|
+-- data/
|   +-- nifty100_symbols.txt
|
+-- docs/
|   +-- README.md
|
+-- scripts/
+-- tests/
+-- .github/
+-- .env.example
+-- requirements.txt
+-- README.md
```

Generated market data, watermarks, and local recovery files are kept outside version control.

## Getting Started

### 1. Requirements

- Python 3.11 or newer
- Git
- Internet connection for Yahoo Finance data extraction

### 2. Clone the repository

```powershell
git clone https://github.com/shubhamyadav-data/Project-2.git
cd Project-2
```

### 3. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 5. Run the pipeline locally

Example: extract data for two NSE-listed companies over the 2024 calendar year.

```powershell
python -m src.main --symbols RELIANCE.NS TCS.NS --start 2024-01-01 --end 2025-01-01
```

**Note:** The `--end` date is exclusive. Use `2025-01-01` to include data through December 31, 2024.

By default, the pipeline runs locally and stores its output under `data/`:

- Raw extraction archives: `data/raw/`
- Active Silver Parquet layer: `data/processed_repaired/`
- Rejected records: `data/quarantine/`
- Gold analytical layer: `data/gold/`
- Incremental extraction state: `data/watermark.json`

### 6. Launch the dashboard

```powershell
streamlit run src/app.py
```

The dashboard uses local Silver Parquet data by default. Historical data can fall back to Yahoo Finance when the local lakehouse data is unavailable. Live market information and supplementary company data are also retrieved through Yahoo Finance.

## Incremental Data Processing

The pipeline tracks extraction progress using per-ticker watermarks.

On subsequent runs, it determines the next extraction date for each ticker, avoiding unnecessary reprocessing of previously loaded dates. Validated records are merged into the Silver layer with duplicate handling.

## Data Quality

Pandera validation checks incoming market data before it enters the Silver layer.

Invalid records are separated into quarantine storage rather than being included in the validated dataset.

The project includes tests covering extraction, validation, incremental processing, storage behavior, Gold-layer calculations, news handling, and local/AWS execution options.

Run the test suite:

```powershell
python -m pytest -q
```

## News and Sentiment

The dashboard supports NewsAPI through the `NEWSAPI_KEY` environment variable.

Without a NewsAPI key, the application can use fallback sources such as Yahoo Finance news and Google News RSS.

To configure optional environment variables, copy `.env.example` to `.env` and add the relevant values.

## Optional AWS Integration

AWS is optional. The default workflow runs locally and does not provision cloud resources.

To enable S3 uploads and Glue table registration, configure an existing S3 bucket and AWS credentials.

Example:

```powershell
$env:STOCK_LAKE_BUCKET = "your-existing-bucket"
$env:GLUE_DATABASE = "market_data_db"
$env:GLUE_TABLE = "daily_ohlcv"
$env:AWS_REGION = "ap-south-1"

python -m src.main --symbols RELIANCE.NS TCS.NS --start 2024-01-01 --end 2025-01-01 --upload-to-aws
```

The dashboard also supports an optional **AWS Athena (S3 Glue)** data source when the required AWS resources and credentials are configured.

## Important Notes

- AWS is not required to run the pipeline locally.
- Historical market data is subject to Yahoo Finance availability.
- Forecasting features are experimental and should not be treated as investment advice.
- Optional integrations require their respective credentials and configuration.

## Author

**Shubham Yadav**

GitHub: [shubhamyadav-data](https://github.com/shubhamyadav-data)