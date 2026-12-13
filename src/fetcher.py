
import logging
import time

import pandas as pd
import yfinance as yf
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


class RateLimitOrTransientError(Exception):
    """Raised when an API call fails due to throttling or transient network errors."""


def _download_once(
    symbol: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    try:
        df = yf.download(
            tickers=symbol,
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:
        raise RateLimitOrTransientError(str(exc)) from exc

    if df is None or df.empty:
        raise ValueError(
            f"No data returned for '{symbol}' "
            f"between {start_date} and {end_date}."
        )

    return df


def _download_with_retry(
    symbol: str,
    start_date: str,
    end_date: str,
    max_retries: int = 4,
) -> pd.DataFrame:
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")

    retryer = Retrying(
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(
            multiplier=2,
            min=2,
            max=30,
        ),
        retry=retry_if_exception_type(
            RateLimitOrTransientError
        ),
        reraise=True,
    )

    for attempt in retryer:
        with attempt:
            return _download_once(
                symbol,
                start_date,
                end_date,
            )

    raise RuntimeError(
        f"Unexpected retry failure for {symbol}."
    )


def fetch_historical_batch(
    symbols: list[str],
    start_date: str | dict[str, str],
    end_date: str,
    delay_sec: float = 1.0,
    max_retries: int = 4,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    results: dict[str, pd.DataFrame] = {}
    failures: dict[str, str] = {}

    for idx, symbol in enumerate(symbols):
        symbol_start = (
            start_date.get(symbol)
            if isinstance(start_date, dict)
            else start_date
        )

        if not symbol_start:
            failures[symbol] = (
                "No start date provided for this symbol."
            )
            logger.error(
                "[%s] Skipping: no start date provided.",
                symbol,
            )
            continue

        try:
            logger.info(
                "[%s/%s] Fetching %s from %s to %s...",
                idx + 1,
                len(symbols),
                symbol,
                symbol_start,
                end_date,
            )

            results[symbol] = _download_with_retry(
                symbol=symbol,
                start_date=symbol_start,
                end_date=end_date,
                max_retries=max_retries,
            )

        except Exception as exc:
            logger.error(
                "[%s] Failed permanently: %s",
                symbol,
                exc,
            )
            failures[symbol] = str(exc)

        if idx < len(symbols) - 1 and delay_sec > 0:
            time.sleep(delay_sec)

    return results, failures
