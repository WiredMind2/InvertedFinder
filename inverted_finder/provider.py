"""Daily adjusted closes from Yahoo Finance, through yfinance.

The only module that downloads prices: a thin wrapper with retry, swapped out
in tests and easy to replace if Yahoo's unofficial API changes again.

yfinance logs per-ticker failures instead of raising them, so a rate-limited
ticker comes back as a missing column, like an unknown symbol. The reasons it
logs are captured here to tell the two apart: a rate limit is worth a retry
(of the missing tickers only), an unknown symbol is not.
"""

import logging
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

MAX_ATTEMPTS = 4
BACKOFF_SECONDS = 2.0
_RATE_LIMITED = re.compile(r"rate.?limit|too many requests", re.IGNORECASE)


class PriceDownloadError(RuntimeError):
    """Yahoo yielded no usable prices, or the download kept failing."""


class _ErrorCapture(logging.Handler):
    """Keeps the error messages yfinance logs during one download.

    Attaching a handler to a logger stops Python's last-resort stderr output,
    so every record is mirrored to stderr first: the diagnostics yfinance
    prints for failed symbols (delisted, unknown, ...) stay visible."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        sys.stderr.write(message + "\n")
        if record.levelno >= logging.ERROR:
            self.messages.append(message)


def _download(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, list[str]]:
    """One yfinance batch download: the frame, and the errors it logged."""
    logger = logging.getLogger("yfinance")
    capture = _ErrorCapture()
    logger.addHandler(capture)
    try:
        frame = yf.download(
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
    finally:
        logger.removeHandler(capture)
    return frame, capture.messages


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
    column per ticker that has data; `missing` lists the tickers without. A
    download that raises is retried with increasing waits, and so are tickers
    Yahoo rate-limited; tickers Yahoo simply does not know are not retried.
    """
    tickers = [t.upper() for t in tickers]
    frame, errors = _with_retries(tickers, start, end, max_attempts, backoff, sleep)
    closes, missing = _split(frame, tickers)

    attempt = 1
    while missing and attempt < max_attempts and _rate_limited(errors):
        sleep(backoff * 2 ** (attempt - 1))
        attempt += 1
        try:
            frame, errors = _download(missing, start, end)
        except Exception:
            continue  # this round recovered nothing; the next one may
        recovered, _ = _split(frame, missing)
        closes = recovered if closes.empty else closes.join(recovered, how="outer")
        closes = closes.sort_index()
        missing = [t for t in missing if t not in closes.columns]

    closes = closes[[t for t in tickers if t in closes.columns]]
    closes = _trim_empty_rows(closes)
    if missing and _rate_limited(errors):
        if closes.empty:
            raise PriceDownloadError(
                f"Yahoo rate-limited the download: all {len(tickers)} tickers "
                f"missing after {attempt} attempts"
            )
        warnings.warn(
            f"Yahoo rate limit: {len(missing)} tickers still without data "
            f"after {attempt} attempts"
        )
    if closes.empty:
        raise PriceDownloadError(
            f"Yahoo returned no prices for any of the {len(tickers)} requested tickers"
        )
    return closes, missing


def _with_retries(tickers, start, end, max_attempts, backoff, sleep):
    """Download, retrying while the call itself raises."""
    for attempt in range(1, max_attempts + 1):
        try:
            return _download(tickers, start, end)
        except Exception as error:  # yfinance raises many types; each deserves a retry
            if attempt == max_attempts:
                raise PriceDownloadError(
                    f"Yahoo download failed after {max_attempts} attempts: {error}"
                ) from error
            sleep(backoff * 2 ** (attempt - 1))


def _split(frame, tickers: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Usable close columns out of a download frame, and the tickers without."""
    if frame is None or frame.empty:
        return pd.DataFrame(), list(tickers)
    try:
        closes = _wide_close(frame, tickers)
    except KeyError as error:
        raise PriceDownloadError(
            f"unexpected yfinance layout, no Close column: {error}"
        ) from error

    closes.index = pd.to_datetime(closes.index)
    closes = closes.sort_index()
    closes.columns = [str(c).upper() for c in closes.columns]
    closes = closes[[t for t in tickers if t in closes.columns]]
    closes = closes.drop(
        columns=[t for t in closes.columns if closes[t].notna().sum() == 0]
    )
    return closes, [t for t in tickers if t not in closes.columns]


def _wide_close(frame: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Tickers-wide close frame out of yfinance's `Price`/`Ticker` layout."""
    if isinstance(frame.columns, pd.MultiIndex):
        return frame["Close"].copy()
    close = frame[["Close"]].copy()
    close.columns = tickers[:1]
    return close


def _trim_empty_rows(closes: pd.DataFrame) -> pd.DataFrame:
    """Drop rows at either end where no ticker has a close: Yahoo returns an
    empty row for a day it has not published yet (seen on 2026-12-03 at 21:00
    New York time, for the whole market). A gap in the middle stays; removing
    it would join two days into one return."""
    if closes.empty:
        return closes
    filled = closes.notna().any(axis=1).to_numpy()
    return closes.iloc[int(np.argmax(filled)) : len(filled) - int(np.argmax(filled[::-1]))]


def _rate_limited(errors: list[str]) -> bool:
    return any(_RATE_LIMITED.search(message) for message in errors)
