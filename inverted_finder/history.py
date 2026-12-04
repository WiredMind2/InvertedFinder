"""A frozen daily price history for the backtests: Yahoo once, on disk.

`python run_backtest.py --download` writes one file and a manifest; every
backtest reads that file and nothing else, so two runs made months apart see
the same prices. The network call stays in `provider.py`.

The file holds adjusted opens and closes for the S&P 500 list of the download
day, SPY (the index with its dividends) and BIL (Treasury bills, the cash
rate). The manifest freezes each member's joining date and sector too, and
the file's sha256: a file that changed is refused.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, provider, report, universe

HISTORY_START = "2007-01-01"
BENCHMARK = "SPY"
CASH = "BIL"
FIELDS = ("Open", "Close")
MANIFESTS = "backtest_history_*.json"


class HistoryError(RuntimeError):
    """No usable history: none frozen, a damaged file, or a download that failed."""


@dataclass(frozen=True)
class History:
    open: pd.DataFrame
    close: pd.DataFrame
    members: pd.DataFrame  # indexed by ticker: security, sector, joined
    frozen_on: str
    path: Path


def download_history(today: date | None = None, start: str = HISTORY_START, fetch=None):
    """Adjusted opens and closes from `start` to the day before `today`, for
    the S&P 500 list, SPY and BIL. Today is left out on purpose: its session
    may still be forming. Returns the price frames, the member table and the
    tickers Yahoo did not give."""
    today = today or date.today()
    tickers = list(dict.fromkeys(universe.load_sp500() + [BENCHMARK, CASH]))
    prices, missing = (fetch or provider.fetch_prices)(tickers, start, today.isoformat(), FIELDS)
    return prices, load_members(), missing


def load_members() -> pd.DataFrame:
    """The constituent table as cached: one row per ticker with its security,
    its sector and the day it joined the index. By ticker: the list and
    Yahoo's price columns are not in the same order."""
    path = config.SP500_CACHE
    if not path.is_file():
        raise HistoryError(
            f"the constituent table {path} is needed for its joining dates and sectors; "
            "run `python run_scan.py` once to cache it"
        )
    table = pd.read_csv(path, dtype=str).dropna(subset=["Symbol"]).drop_duplicates("Symbol")

    def column(name: str, default: str) -> np.ndarray:  # values, not a Series: the index below is the tickers
        return table[name].fillna(default).to_numpy() if name in table else np.full(len(table), default)

    members = pd.DataFrame(
        {"security": column("Security", ""), "sector": column("GICS Sector", "unknown"), "joined": pd.to_datetime(column("Date added", ""), errors="coerce")},
        index=table["Symbol"].map(universe.to_yahoo_symbol),
    )
    members.index.name = "ticker"
    return members


def freeze_history(data_dir=None, today: date | None = None, fetch=None) -> tuple[Path, list[str]]:
    """Download once and write the history and its manifest. Returns the
    manifest's path and the tickers Yahoo did not give. Nothing is left
    behind when the download fails."""
    today = today or date.today()
    prices, members, missing = download_history(today, fetch=fetch)
    for needed in (BENCHMARK, CASH):
        if needed not in prices["Close"].columns:
            raise HistoryError(f"Yahoo returned no prices for {needed}, which every backtest needs")
    frame = pd.concat({"Open": prices["Open"], "Close": prices["Close"]}, axis=1)
    frame.index = _plain_dates(frame.index)
    frame.index.name = "Date"
    data_dir = Path(data_dir or config.DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    stem = data_dir / f"backtest_history_{today.isoformat()}"
    manifest_path = stem.with_suffix(".json")
    archive = _archive_of(manifest_path)
    report._replace(archive, lambda path: frame.to_csv(path, compression="gzip"))
    manifest = {
        "frozen_on": today.isoformat(),
        "source": "Yahoo Finance through yfinance; opens and closes adjusted for splits and dividends",
        "first_day": f"{frame.index[0]:%Y-%m-%d}",
        "last_day": f"{frame.index[-1]:%Y-%m-%d}",
        "days": len(frame),
        "tickers": list(prices["Close"].columns),
        "missing": missing,
        "sha256": sha256_of(archive),
        "members": {
            ticker: {
                "security": row["security"],
                "sector": row["sector"],
                "joined": None if pd.isna(row["joined"]) else f"{row['joined']:%Y-%m-%d}",
            }
            for ticker, row in members.iterrows()
        },
    }
    report._replace(manifest_path, lambda path: path.write_text(json.dumps(manifest, indent=1), encoding="utf-8"))
    return manifest_path, missing


def latest_history(data_dir=None) -> Path | None:
    """The newest frozen history's manifest, when its file is still there."""
    data_dir = Path(data_dir or config.DATA_DIR)
    found = sorted(data_dir.glob(MANIFESTS)) if data_dir.is_dir() else []
    return next((path for path in reversed(found) if _archive_of(path).is_file()), None)


def load_history(manifest_path) -> History:
    """The frozen history its manifest describes; refused when the file
    changed since it was frozen."""
    manifest_path = Path(manifest_path)
    archive = _archive_of(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HistoryError(f"cannot read the history's manifest {manifest_path}: {error}") from error
    if not archive.is_file():
        raise HistoryError(f"the history file {archive} is missing; freeze the history again with --download")
    digest = sha256_of(archive)
    frozen = str(manifest.get("sha256"))
    if digest != frozen:
        raise HistoryError(
            f"the history file {archive.name} changed since it was frozen (sha256 {digest[:12]}, "
            f"not {frozen[:12]}); freeze it again with --download"
        )
    frame = pd.read_csv(archive, header=[0, 1], index_col=0)
    frame.index = _plain_dates(frame.index)
    frame = frame.dropna(axis=0, how="all")
    members = pd.DataFrame(
        [
            {"ticker": ticker, "security": row["security"], "sector": row["sector"], "joined": row["joined"]}
            for ticker, row in manifest.get("members", {}).items()
        ]
    )
    members["joined"] = pd.to_datetime(members["joined"], errors="coerce")
    members = members.set_index("ticker")
    return History(
        open=frame["Open"],
        close=frame["Close"],
        members=members,
        frozen_on=str(manifest.get("frozen_on", "")),
        path=archive,
    )


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive_of(manifest_path: Path) -> Path:
    return manifest_path.with_name(manifest_path.stem + ".csv.gz")


def manifest_of(path) -> Path:
    """A frozen history's manifest, given that or its file."""
    path = Path(path)
    return path.with_name(path.name[: -len(".csv.gz")] + ".json") if path.name.endswith(".csv.gz") else path


def _plain_dates(index) -> pd.DatetimeIndex:
    """Trading days as plain dates, whatever time zone Yahoo stamped them with."""
    index = pd.to_datetime(index)
    return index.tz_localize(None) if index.tz is not None else index
