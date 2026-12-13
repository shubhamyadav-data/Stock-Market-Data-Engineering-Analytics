
import os
from pathlib import Path
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


@dataclass(frozen=True)
class PipelineConfig:
    local_raw_dir: Path = DATA_DIR / "raw"

    # Repaired Silver dataset is now the active source of truth.
    local_processed_dir: Path = DATA_DIR / "processed_repaired"

    local_quarantine_dir: Path = DATA_DIR / "quarantine"
    local_gold_dir: Path = DATA_DIR / "gold"
    watermark_file: Path = DATA_DIR / "watermark.json"

    s3_bucket: str = os.getenv(
        "STOCK_LAKE_BUCKET",
        "your-stock-data-lake",
    )
    raw_prefix: str = "raw/yfinance"
    curated_prefix: str = "curated/daily_ohlcv"
    quarantine_prefix: str = "quarantine/daily_ohlcv"

    glue_database: str = os.getenv(
        "GLUE_DATABASE",
        "market_data_db",
    )
    glue_table: str = os.getenv(
        "GLUE_TABLE",
        "daily_ohlcv",
    )
    aws_region: str = os.getenv(
        "AWS_REGION",
        "ap-south-1",
    )

    request_delay_sec: float = 1.0
    max_retries: int = 4

    def ensure_local_dirs(self) -> None:
        self.local_raw_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        self.local_processed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        self.local_quarantine_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        self.local_gold_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
