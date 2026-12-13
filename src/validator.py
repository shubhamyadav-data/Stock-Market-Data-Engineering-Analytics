
import re

import pandera.pandas as pa
from pandera.pandas import Column, Check


SYMBOL_PATTERN = re.compile(
    r"^[A-Z0-9]{1,15}([.-][A-Z]{1,4})?$"
)


def validate_symbols(
    symbols: list[str]
) -> tuple[list[str], list[str]]:
    """Validate and deduplicate stock ticker symbols."""

    valid = []
    invalid = []
    seen = set()

    for raw_sym in symbols:
        sym = raw_sym.strip().upper()

        if not sym or sym in seen:
            continue

        seen.add(sym)

        if SYMBOL_PATTERN.fullmatch(sym):
            valid.append(sym)
        else:
            invalid.append(raw_sym)

    return valid, invalid


ohlcv_schema = pa.DataFrameSchema(
    columns={
        "ticker": Column(str, nullable=False),
        "trade_date": Column(
            "datetime64[ns, UTC]",
            nullable=False
        ),
        "open": Column(float, Check.gt(0), nullable=False),
        "high": Column(float, Check.gt(0), nullable=False),
        "low": Column(float, Check.gt(0), nullable=False),
        "close": Column(float, Check.gt(0), nullable=False),
        "adj_close": Column(float, Check.gt(0), nullable=False),
        "volume": Column("int64", Check.ge(0), nullable=False),
        "year": Column("int32", nullable=False),
        "month": Column("int32", nullable=False),
    },
    checks=[
        Check(
            lambda df: df["high"] >= df["low"],
            error="High < Low violation"
        ),
        Check(
            lambda df: df["high"] >= df["open"],
            error="High < Open violation"
        ),
        Check(
            lambda df: df["high"] >= df["close"],
            error="High < Close violation"
        ),
        Check(
            lambda df: df["low"] <= df["open"],
            error="Low > Open violation"
        ),
        Check(
            lambda df: df["low"] <= df["close"],
            error="Low > Close violation"
        ),
    ],
    unique=["ticker", "trade_date"],
    coerce=True,
)
