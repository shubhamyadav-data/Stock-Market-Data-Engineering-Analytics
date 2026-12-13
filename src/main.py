
import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.config import PipelineConfig
from src.validator import validate_symbols
from src.fetcher import fetch_historical_batch
from src.storage import (
    archive_raw,
    transform_and_clean,
    validate_and_load_parquet,
)
from src.gold_layer import (
    get_next_start_date,
    build_gold_mart,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

logger = logging.getLogger("stock_etl")


def run(
    symbols: list[str],
    start_date: str,
    end_date: str,
    local_only: bool = True,
) -> None:
    config = PipelineConfig()
    config.ensure_local_dirs()

    run_ts = datetime.now(timezone.utc)

    if end_date < start_date:
        raise ValueError(
            "End date cannot be earlier than start date."
        )

    if not local_only and (
        not config.s3_bucket
        or config.s3_bucket == "your-stock-data-lake"
    ):
        raise ValueError(
            "AWS upload was requested, but STOCK_LAKE_BUCKET "
            "is not configured."
        )

    valid_symbols, invalid_symbols = validate_symbols(
        symbols
    )

    if invalid_symbols:
        logger.warning(
            "Rejected invalid symbols: %s",
            invalid_symbols,
        )

    if not valid_symbols:
        raise ValueError(
            "No valid stock symbols provided."
        )

    silver_dir = config.local_processed_dir

    pending_starts: dict[str, str] = {}

    # Determine the next extraction date separately for each ticker.
    for symbol in valid_symbols:
        next_start = get_next_start_date(
            silver_dir=silver_dir,
            ticker=symbol,
            default_start=start_date,
            watermark_file=config.watermark_file,
        )

        if next_start <= end_date:
            pending_starts[symbol] = next_start

        else:
            logger.info(
                "[SKIP] %s already up to date through %s",
                symbol,
                end_date,
            )

    # Extract and load new records.
    if pending_starts:
        logger.info(
            "Incremental extraction for %s ticker(s).",
            len(pending_starts),
        )

        raw_data, failed_symbols = fetch_historical_batch(
            symbols=list(pending_starts),
            start_date=pending_starts,
            end_date=end_date,
            delay_sec=config.request_delay_sec,
            max_retries=config.max_retries,
        )

        if failed_symbols:
            logger.warning(
                "Symbols failed during extraction: %s",
                failed_symbols,
            )

        if not raw_data:
            raise RuntimeError(
                "Extraction failed for all pending symbols."
            )

        archive_raw(
            raw_data,
            config,
            run_ts,
            local_only=local_only,
        )

        transformed_df = transform_and_clean(
            raw_data
        )

        validate_and_load_parquet(
            transformed_df,
            config,
            run_ts,
            local_only=local_only,
        )

    else:
        logger.info(
            "All requested symbols are already up to date "
            "in Silver Parquet."
        )

    # Build Gold using explicitly configured paths.
    gold_df = build_gold_mart(
        silver_dir=silver_dir,
        gold_dir=config.local_gold_dir,
        watermark_file=config.watermark_file,
    )

    if not gold_df.empty:
        logger.info(
            "[GOLD] Built analytical mart with %s rows "
            "across %s tickers.",
            f"{len(gold_df):,}",
            gold_df["ticker"].nunique(),
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stock Market Historical ETL Pipeline"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--symbols",
        nargs="+",
        help="Ticker symbols (e.g. RELIANCE.NS TCS.NS)",
    )

    group.add_argument(
        "--symbols-file",
        type=str,
        help="Path to newline-delimited ticker file",
    )

    parser.add_argument(
        "--start",
        required=True,
        help="Start date YYYY-MM-DD",
    )

    parser.add_argument(
        "--end",
        required=True,
        help="End date YYYY-MM-DD (exclusive)",
    )

    aws_group = parser.add_mutually_exclusive_group()

    aws_group.add_argument(
        "--local-only",
        dest="local_only",
        action="store_true",
        help="Write only to local data/ folder (default)",
    )

    aws_group.add_argument(
        "--upload-to-aws",
        dest="local_only",
        action="store_false",
        help="Upload data to AWS S3 and Glue (requires AWS setup)",
    )

    parser.set_defaults(
        local_only=True
    )

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    if args.symbols_file:
        symbols = [
            line.strip()
            for line in Path(
                args.symbols_file
            ).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
            and not line.strip().startswith("#")
        ]

    else:
        symbols = args.symbols

    run(
        symbols=symbols,
        start_date=args.start,
        end_date=args.end,
        local_only=args.local_only,
    )
