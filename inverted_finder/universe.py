"""Universes: S&P 500 constituents (cache, then Wikipedia, then a committed
snapshot) and user ticker lists."""

import io
import re
import warnings
from pathlib import Path

import pandas as pd
import requests

from . import config

_HEADER_WORDS = {"TICKER", "TICKERS", "SYMBOL", "SYMBOLS"}
_KEEP_COLUMNS = ("Symbol", "Security", "GICS Sector", "Date added")
_FETCHED_RE = re.compile(r"^# fetched (\d{4}-\d{2}-\d{2})")


def parse_ticker_list(text: str) -> list[str]:
    """Parse comma- or newline-separated tickers: uppercase, deduplicated, order kept."""
    tickers: list[str] = []
    for token in text.replace("\n", ",").split(","):
        _add(tickers, token)
    return tickers


def load_tickers_file(path) -> list[str]:
    """One ticker per line, or the first column of a CSV. `#` starts a comment."""
    tickers: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        first = line.split(",")[0].strip()
        if not tickers and first.upper() in _HEADER_WORDS:
            continue
        _add(tickers, first)
    return tickers


def to_yahoo_symbol(symbol: str) -> str:
    """Wikipedia writes class shares as BRK.B; Yahoo quotes them as BRK-B."""
    return symbol.strip().upper().replace(".", "-")


def parse_sp500_tables(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Pick the constituent table out of the parsed Wikipedia tables."""
    for table in tables:
        columns = [str(c) for c in table.columns]
        if "Symbol" in columns and "Security" in columns:
            keep = [c for c in _KEEP_COLUMNS if c in columns]
            return table[keep].copy()
    raise ValueError(
        "no S&P 500 constituent table (no table with Symbol and Security columns)"
    )


def fetch_sp500_table() -> pd.DataFrame:
    """Download the constituent table from Wikipedia and cache it."""
    response = requests.get(
        config.SP500_URL, headers={"User-Agent": config.USER_AGENT}, timeout=30
    )
    response.raise_for_status()
    table = parse_sp500_tables(pd.read_html(io.StringIO(response.text)))
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.SP500_CACHE, index=False)
    return table


def snapshot_date() -> str:
    """Fetch date recorded in the committed snapshot's header, if any."""
    for line in config.SP500_SNAPSHOT.read_text(encoding="utf-8").splitlines():
        match = _FETCHED_RE.match(line)
        if match:
            return match.group(1)
    return "unknown date"


def _read_snapshot() -> list[str]:
    lines = config.SP500_SNAPSHOT.read_text(encoding="utf-8").splitlines()
    return parse_ticker_list("\n".join(line for line in lines if not line.startswith("#")))


def load_sp500(refresh: bool = False) -> list[str]:
    """S&P 500 symbols as Yahoo tickers: cache, else Wikipedia, else the snapshot."""
    if config.SP500_CACHE.exists() and not refresh:
        cached = _cached_symbols()
        if cached is not None:
            return cached
    try:
        table = fetch_sp500_table()
    except Exception as error:
        # Offline, rate-limited or a changed layout: the snapshot is the safety net.
        warnings.warn(
            f"S&P 500 download failed ({error}); "
            f"using the committed snapshot from {snapshot_date()}"
        )
        return _read_snapshot()
    return [to_yahoo_symbol(s) for s in table["Symbol"]]


def _cached_symbols() -> list[str] | None:
    """Symbols from the cached table, or None when the cache is unusable."""
    try:
        cached = pd.read_csv(config.SP500_CACHE, dtype=str)
        return [to_yahoo_symbol(s) for s in cached["Symbol"]]
    except Exception as error:  # a truncated or hand-edited cache is disposable
        warnings.warn(
            f"ignored the damaged S&P 500 cache {config.SP500_CACHE} ({type(error).__name__}: "
            f"{error}); fetching the list again"
        )
        return None


def _add(tickers: list[str], token: str) -> None:
    ticker = token.strip().upper()
    if ticker and ticker not in tickers:
        tickers.append(ticker)
