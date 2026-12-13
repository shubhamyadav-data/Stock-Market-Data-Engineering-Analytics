import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

source = Path("data/processed")
target = Path("data/processed_repaired")

if target.exists():
    raise FileExistsError(f"{target} already exists. Stop and inspect it first.")

print("Reading original Silver dataset...")
df = pq.ParquetDataset(source).read().to_pandas()

print(f"Original rows: {len(df):,}")

keys = ["ticker", "trade_date"]

# Keep the first consistent value for all columns except adjusted close.
aggregations = {
    col: ("median" if col == "adj_close" else "first")
    for col in df.columns
    if col not in keys
}

print("Deduplicating ticker/date records...")
clean = (
    df.groupby(keys, as_index=False, sort=True)
      .agg(aggregations)
)

print(f"Repaired rows: {len(clean):,}")
print(f"Unique tickers: {clean['ticker'].nunique():,}")
print(f"Duplicate keys remaining: {clean.duplicated(keys).sum():,}")
print(f"Null values remaining: {clean.isna().sum().sum():,}")

print("Writing repaired Silver dataset...")
target.mkdir(parents=True, exist_ok=True)

clean.to_parquet(
    target,
    engine="pyarrow",
    compression="snappy",
    partition_cols=["year", "month"],
    index=False
)

# Read back from disk to verify the actual Parquet output.
check = pq.ParquetDataset(target).read().to_pandas()

print("\n--- REPAIRED DATASET VERIFICATION ---")
print("Rows:", len(check))
print("Unique tickers:", check["ticker"].nunique())
print("Duplicate ticker/date rows:", check.duplicated(keys).sum())
print("Date range:", check["trade_date"].min(), "to", check["trade_date"].max())
print("Null values:", check.isna().sum().sum())

assert len(check) == 117632, "Unexpected repaired row count."
assert check["ticker"].nunique() == 98, "Unexpected ticker count."
assert check.duplicated(keys).sum() == 0, "Duplicate keys remain."
assert check.isna().sum().sum() == 0, "Null values found."

print("\nSUCCESS: Repaired Silver dataset passed verification.")
