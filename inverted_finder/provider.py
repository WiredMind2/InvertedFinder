"""Daily adjusted closes from Yahoo Finance, through yfinance.

The only module that downloads prices: a thin wrapper with retry, swapped out
in tests and easy to replace if Yahoo's unofficial API changes again.
"""

import time

import pandas as pd
import yfinance as yf

MAX_ATTEMPTS = 4
BACKOFF_SECONDS = 2.0


class PriceDownloadError(RuntimeError):
    """Yahoo yielded no usable prices, or the download kept failing."""


def _download(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    return yf.download(
        tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,  # Close is split/dividend-adjusted; there is no Adj Close
        actions=False,
        group_by="column",
        progress=False,
        threads=True,
    )


def fetch_closes(
    tickers: list[str],
    start: str,
    end: str,
    max_attempts: int = MAX_ATTEMPTS,
    backoff: float = BACKOFF_SECONDS,
    sleep=time.sleep,
) -> tuple[pd.DataFrame, list[str]]:
    """Adjusted daily closes for `tickers` from `start` to `end`.

    Returns `(closes, missing)`: `closes` is indexed by trading date with one
    column per ticker that has data; `missing` lists the tickers Yahoo knows
    nothing about. A download that raises is retried with increasing waits.
    """
    tickers = [t.upper() for t in tickers]
    for attempt in range(1, max_attempts + 1):
        try:
            frame = _download(tickers, start, end)
            break
        except Exception as error:  # yfinance raises many types; each deserves a retry
            if attempt == max_attempts:
                raise PriceDownloadError(
                    f"Yahoo download failed after {max_attempts} attempts: {error}"
                ) from error
            sleep(backoff * 2 ** (attempt - 1))

    if frame is None or frame.empty:
        raise PriceDownloadError(
            f"Yahoo returned no prices for any of the {len(tickers)} requested tickers"
        )
    try:
        closes = _wide_close(frame, tickers)
    except KeyError as error:
        raise PriceDownloadError(f"unexpected yfinance layout, no Close column: {error}") from error

    closes.index = pd.to_datetime(closes.index)
    closes = closes.sort_index()
    closes.columns = [str(c).upper() for c in closes.columns]
    closes = closes[[t for t in tickers if t in closes.columns]]
    empty = [t for t in closes.columns if closes[t].notna().sum() == 0]
    closes = closes.drop(columns=empty)
    if closes.empty:
        raise PriceDownloadError(
            f"Yahoo returned no prices for any of the {len(tickers)} requested tickers"
        )
    missing = [t for t in tickers if t not in closes.columns]
    return closes, missing


def _wide_close(frame: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Tickers-wide close frame out of yfinance's `Price`/`Ticker` layout."""
    if isinstance(frame.columns, pd.MultiIndex):
        return frame["Close"].copy()
    close = frame[["Close"]].copy()
    close.columns = tickers[:1]
    return close
