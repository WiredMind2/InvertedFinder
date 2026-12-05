import socket
from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests
import yfinance

from inverted_finder import config, history, universe

TICKERS = [f"T{k}" for k in range(12)]  # the stocks of the frozen history the command line is tried on


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Every test runs offline. Python sockets are blocked, and the two
    network entry points the project uses are replaced by raising stubs
    (yfinance downloads through libcurl, which Python's socket module
    cannot see). A test that needs one of them patches it with its own fake."""

    def _blocked(*args, **kwargs):
        raise RuntimeError("network access is blocked in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(yfinance, "download", _blocked)
    monkeypatch.setattr(requests, "get", _blocked)


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """A frozen synthetic history under data/: twenty-three months of twelve stocks, SPY and a steady BIL."""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "SP500_CACHE", tmp_path / "sp500.csv")
    (tmp_path / "sp500.csv").write_text(
        "Symbol,Security,GICS Sector,Date added\n" + "".join(f"{t},Stock {t},Test,2000-01-01\n" for t in TICKERS),
        encoding="utf-8",
    )
    monkeypatch.setattr(universe, "load_sp500", lambda refresh=False: TICKERS)
    days = pd.bdate_range(end="2025-12-31", periods=480)
    names = [*TICKERS, "SPY", "BIL"]
    close = 100.0 * np.cumprod(1.0 + np.random.default_rng(1).normal(0.0, 0.01, (len(days), len(names))), axis=0)
    close[:, -1] = 100.0 * 1.0001 ** np.arange(len(days))
    close = pd.DataFrame(close, index=days.tz_localize("America/New_York"), columns=names)
    opening = close * (1.0 + np.random.default_rng(2).normal(0.0, 0.002, close.shape))

    def fetch(tickers, start, end, fields):
        return {"Open": opening[list(tickers)], "Close": close[list(tickers)]}, []

    path, missing = history.freeze_history(data, today=date(2026, 1, 2), fetch=fetch)
    assert missing == []
    return data
