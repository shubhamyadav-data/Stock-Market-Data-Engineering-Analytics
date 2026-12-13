
import logging
import shutil
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import boto3
import pandas as pd
import pandera.pandas as pa
import awswrangler as wr

from src.config import PipelineConfig
from src.validator import ohlcv_schema

logger = logging.getLogger(__name__)

KEY_COLUMNS = ["ticker", "trade_date"]
VALUE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "year",
    "month",
]


def archive_raw(
    raw_map: dict[str, pd.DataFrame],
    config: PipelineConfig,
    run_ts: datetime,
    local_only: bool = False,
) -> None:
    date_path = run_ts.strftime("year=%Y/month=%m/day=%d")
    local_dir = config.local_raw_dir / date_path
    local_dir.mkdir(parents=True, exist_ok=True)

    s3 = (
        None
        if local_only
        else boto3.client("s3", region_name=config.aws_region)
    )

    for symbol, df in raw_map.items():
        reset_df = df.reset_index()
        reset_df.columns = [
            c[0] if isinstance(c, tuple) else c
            for c in reset_df.columns
        ]

        payload = reset_df.to_json(
            orient="records",
            date_format="iso",
        )

        filename = (
            f"{symbol}_{run_ts.strftime('%H%M%S_%f')}.json"
        )

        (local_dir / filename).write_text(
            payload,
            encoding="utf-8",
        )

        if s3:
            s3_key = f"{config.raw_prefix}/{date_path}/{filename}"

            s3.put_object(
                Bucket=config.s3_bucket,
                Key=s3_key,
                Body=payload.encode("utf-8"),
                ContentType="application/json",
            )

    logger.info(
        "Archived %s raw payloads to %s",
        len(raw_map),
        local_dir,
    )


def transform_and_clean(
    raw_map: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    frames = []

    for symbol, raw_df in raw_map.items():
        df = raw_df.reset_index().copy()

        df.columns = [
            (
                c[0].lower().replace(" ", "_")
                if isinstance(c, tuple)
                else str(c).lower().replace(" ", "_")
            )
            for c in df.columns
        ]

        if "date" not in df.columns:
            raise ValueError(
                f"Missing date column in data for {symbol}."
            )

        df["ticker"] = symbol
        df["trade_date"] = pd.to_datetime(
            df["date"],
            utc=True,
            errors="coerce",
        )

        df["year"] = df["trade_date"].dt.year.astype("Int32")
        df["month"] = df["trade_date"].dt.month.astype("Int32")

        required = [
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]

        df = df.dropna(
            subset=["trade_date"] + required
        )

        if "adj_close" not in df.columns:
            raise ValueError(
                f"Missing adjusted close data for {symbol}."
            )

        columns = [
            "ticker",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
            "year",
            "month",
        ]

        frames.append(df[columns])

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    return combined.drop_duplicates(
        subset=KEY_COLUMNS,
        keep="last",
    ).reset_index(drop=True)


def _write_local_silver(
    clean_df: pd.DataFrame,
    silver_dir: Path,
) -> None:
    """
    Merge incoming records with existing Silver data.

    Incoming records take precedence for matching ticker/date keys.
    The full merged dataset is written to a temporary directory
    before the active directory is replaced.
    """

    silver_dir = Path(silver_dir)
    silver_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    existing_df = pd.DataFrame()

    if silver_dir.exists():
        existing_df = pd.read_parquet(silver_dir)

    combined = pd.concat(
        [existing_df, clean_df],
        ignore_index=True,
    )

    combined["trade_date"] = pd.to_datetime(
        combined["trade_date"],
        utc=True,
    )

    combined = combined.sort_values(
        KEY_COLUMNS,
        kind="stable",
    )

    combined = combined.drop_duplicates(
        subset=KEY_COLUMNS,
        keep="last",
    ).reset_index(drop=True)

    if combined.duplicated(KEY_COLUMNS).any():
        raise RuntimeError(
            "Silver merge failed: duplicate ticker/date keys remain."
        )

    temp_dir = silver_dir.parent / (
        f"{silver_dir.name}_tmp_{uuid4().hex}"
    )

    backup_dir = silver_dir.parent / (
        f"{silver_dir.name}_swap_backup_{uuid4().hex}"
    )

    try:
        combined.to_parquet(
            temp_dir,
            engine="pyarrow",
            compression="snappy",
            partition_cols=["year", "month"],
            index=False,
        )

        # Verify the written dataset before replacing active Silver.
        verification = pd.read_parquet(temp_dir)

        if verification.duplicated(KEY_COLUMNS).any():
            raise RuntimeError(
                "Temporary Silver dataset contains duplicate keys."
            )

        if len(verification) != len(combined):
            raise RuntimeError(
                "Temporary Silver row count does not match merged data."
            )

        # Preserve the previous directory until the new one is ready.
        if silver_dir.exists():
            silver_dir.rename(backup_dir)

        try:
            temp_dir.rename(silver_dir)
        except Exception:
            if backup_dir.exists() and not silver_dir.exists():
                backup_dir.rename(silver_dir)
            raise

        # The backup is retained for recovery.
        if backup_dir.exists():
            logger.info(
                "Previous Silver directory preserved at %s",
                backup_dir,
            )

        logger.info(
            "Silver merge complete: %s unique records.",
            f"{len(combined):,}",
        )

    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)


def validate_and_load_parquet(
    df: pd.DataFrame,
    config: PipelineConfig,
    run_ts: datetime,
    local_only: bool = False,
) -> None:
    if df.empty:
        logger.warning(
            "Transformed DataFrame is empty. Skipping Parquet load."
        )
        return

    try:
        clean_df = ohlcv_schema.validate(
            df,
            lazy=True,
        )

    except pa.errors.SchemaErrors as err:
        logger.error(
            "Validation failed. Quarantining invalid records."
        )

        bad_indices = (
            err.failure_cases["index"]
            .dropna()
            .unique()
        )

        bad_df = df.loc[
            df.index.isin(bad_indices)
        ]

        config.local_quarantine_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        q_file = (
            f"run_{run_ts.strftime('%Y%m%d_%H%M%S_%f')}.parquet"
        )

        bad_df.to_parquet(
            config.local_quarantine_dir / q_file,
            index=False,
            compression="snappy",
        )

        if not local_only:
            wr.s3.to_parquet(
                df=bad_df,
                path=(
                    f"s3://{config.s3_bucket}/"
                    f"{config.quarantine_prefix}/{q_file}"
                ),
            )

        clean_df = df.drop(
            index=bad_indices
        )

        if clean_df.empty:
            raise RuntimeError(
                "All records failed schema validation."
            ) from err

    _write_local_silver(
        clean_df,
        config.local_processed_dir,
    )

    if local_only:
        return

    # Upload the complete merged dataset to S3.
    # Overwriting the complete dataset avoids losing older
    # records within an existing month partition.
    complete_silver = pd.read_parquet(
        config.local_processed_dir
    )

    curated_path = (
        f"s3://{config.s3_bucket}/"
        f"{config.curated_prefix}/"
    )

    existing_dbs = wr.catalog.databases()

    if config.glue_database not in existing_dbs["Database"].values:
        wr.catalog.create_database(
            name=config.glue_database
        )

    wr.s3.to_parquet(
        df=complete_silver,
        path=curated_path,
        dataset=True,
        database=config.glue_database,
        table=config.glue_table,
        partition_cols=["year", "month"],
        mode="overwrite",
        compression="snappy",
    )

    logger.info(
        "Uploaded complete Silver dataset to %s "
        "and registered Glue table %s.%s.",
        curated_path,
        config.glue_database,
        config.glue_table,
    )
