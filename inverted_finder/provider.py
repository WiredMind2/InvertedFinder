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
    prices, missing = fetch_prices(tickers, start, end, ("Close",), max_attempts, backoff, sleep)
    return prices["Close"], missing


def fetch_prices(
    tickers: list[str],
    start: str,
    end: str,
    fields: tuple[str, ...] = ("Close",),
    max_attempts: int = MAX_ATTEMPTS,
    backoff: float = BACKOFF_SECONDS,
    sleep=time.sleep,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Adjusted daily prices for `tickers` from `start` to `end`, one frame per
    field of `fields` (`Open`, `Close`, ...), all on the same trading days and
    the same tickers.

    Returns `(prices, missing)`: each frame is indexed by trading date with
    one column per ticker that has data; `missing` lists the tickers without.
    The retries are those of `fetch_closes`.
    """
    tickers = [t.upper() for t in tickers]
    frame, errors = _with_retries(tickers, start, end, max_attempts, backoff, sleep)
    prices, missing = _split(frame, tickers, fields)

    attempt = 1
    while missing and attempt < max_attempts and _rate_limited(errors):
        sleep(backoff * 2 ** (attempt - 1))
        attempt += 1
        try:
            frame, errors = _download(missing, start, end)
        except Exception:
            continue  # this round recovered nothing; the next one may
        recovered, _ = _split(frame, missing, fields)
        prices = {field: _joined(prices[field], recovered[field]) for field in fields}
        missing = [t for t in missing if t not in prices[fields[0]].columns]

    prices = {
        field: _trim_empty_rows(frame[[t for t in tickers if t in frame.columns]])
        for field, frame in prices.items()
    }  # back in the order asked for, a recovered ticker included
    if missing and _rate_limited(errors):
        if prices[fields[0]].empty:
            raise PriceDownloadError(
                f"Yahoo rate-limited the download: all {len(tickers)} tickers "
                f"missing after {attempt} attempts"
            )
        warnings.warn(
            f"Yahoo rate limit: {len(missing)} tickers still without data "
            f"after {attempt} attempts"
        )
    if prices[fields[0]].empty:
        raise PriceDownloadError(
            f"Yahoo returned no prices for any of the {len(tickers)} requested tickers"
        )
    return prices, missing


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


def _split(frame, tickers: list[str], fields: tuple[str, ...]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Usable columns per field out of a download frame, and the tickers without."""
    if frame is None or frame.empty:
        return {field: pd.DataFrame() for field in fields}, list(tickers)
    try:
        prices = {field: _wide(frame, field, tickers) for field in fields}
    except KeyError as error:
        raise PriceDownloadError(
            f"unexpected yfinance layout, no {error.args[0]} column"
        ) from error

    present = set(tickers)
    for field, wide in prices.items():
        wide.index = pd.to_datetime(wide.index)
        wide = wide.sort_index()
        wide.columns = [str(c).upper() for c in wide.columns]
        wide = wide[[t for t in tickers if t in wide.columns]]
        present &= set(wide.columns[wide.notna().sum() > 0])
        prices[field] = wide
    keep = [t for t in tickers if t in present]  # a ticker without a price in every field is left out of all of them
    return {field: prices[field][keep] for field in fields}, [t for t in tickers if t not in present]


def _joined(existing: pd.DataFrame, recovered: pd.DataFrame) -> pd.DataFrame:
    return recovered if existing.empty else existing.join(recovered, how="outer").sort_index()


def _wide(frame: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    """Tickers-wide frame of one price field out of yfinance's `Price`/`Ticker`
    layout."""
    if isinstance(frame.columns, pd.MultiIndex):
        return frame[field].copy()
    wide = frame[[field]].copy()
    wide.columns = tickers[:1]
    return wide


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
