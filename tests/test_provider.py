import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

from inverted_finder import provider

DATES = pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04"])


def _yf_frame(closes: dict, dates=DATES) -> pd.DataFrame:
    """Shape yfinance returns for a list of tickers: (Price, Ticker) columns."""
    columns = pd.MultiIndex.from_tuples(
        [("Close", t) for t in closes], names=["Price", "Ticker"]
    )
    frame = pd.DataFrame(closes, index=dates)
    frame.columns = columns
    return frame


@pytest.fixture(autouse=True)
def _yfinance_never_called(monkeypatch):
    """Every test swaps `provider._download`; a stray real call must fail."""

    def _blocked(*args, **kwargs):
        raise RuntimeError("real yfinance download attempted in a test")

    monkeypatch.setattr(provider.yf, "download", _blocked)


def _recording_sleep():
    sleeps = []
    return sleeps, sleeps.append


def test_fetch_closes_returns_wide_close_frame(monkeypatch):
    frame = _yf_frame({"MSFT": [100.0, 101.0, 102.0], "AAPL": [200.0, 201.0, 202.0]})
    monkeypatch.setattr(provider, "_download", lambda *a, **k: frame)

    closes, missing = provider.fetch_closes(["AAPL", "MSFT"], "2026-11-01", "2026-11-05")

    assert list(closes.columns) == ["AAPL", "MSFT"]
    assert not isinstance(closes.columns, pd.MultiIndex)
    assert isinstance(closes.index, pd.DatetimeIndex)
    assert closes.index.is_monotonic_increasing
    assert closes["AAPL"].tolist() == [200.0, 201.0, 202.0]
    assert missing == []


def test_fetch_closes_passes_adjustment_settings(monkeypatch):
    seen = {}

    def fake_download(tickers, **kwargs):
        seen.update(tickers=tickers, **kwargs)
        return _yf_frame({"AAPL": [1.0, 2.0, 3.0]})

    monkeypatch.setattr(provider.yf, "download", fake_download)
    provider.fetch_closes(["aapl"], "2026-11-01", "2026-11-05")
    assert seen["tickers"] == ["AAPL"]
    assert seen["auto_adjust"] is True
    assert seen["interval"] == "1d"
    assert seen["start"] == "2026-11-01"
    assert seen["end"] == "2026-11-05"


def test_fetch_closes_drops_unknown_tickers(monkeypatch):
    # As observed live: an unknown symbol gets no Close column at all.
    frame = _yf_frame({"AAPL": [1.0, 2.0, 3.0]})
    monkeypatch.setattr(provider, "_download", lambda *a, **k: frame)

    closes, missing = provider.fetch_closes(["AAPL", "NOPE_XYZ"], "2026-11-01", "2026-11-05")

    assert list(closes.columns) == ["AAPL"]
    assert missing == ["NOPE_XYZ"]


def test_fetch_closes_drops_all_nan_tickers(monkeypatch):
    frame = _yf_frame({"AAPL": [1.0, 2.0, 3.0], "HALT": [float("nan")] * 3})
    monkeypatch.setattr(provider, "_download", lambda *a, **k: frame)

    closes, missing = provider.fetch_closes(["HALT", "AAPL"], "2026-11-01", "2026-11-05")

    assert list(closes.columns) == ["AAPL"]
    assert missing == ["HALT"]


def test_fetch_closes_keeps_tickers_with_partial_history(monkeypatch):
    frame = _yf_frame({"IPO": [float("nan"), 10.0, 11.0], "AAPL": [1.0, 2.0, 3.0]})
    monkeypatch.setattr(provider, "_download", lambda *a, **k: frame)

    closes, missing = provider.fetch_closes(["AAPL", "IPO"], "2026-11-01", "2026-11-05")

    assert list(closes.columns) == ["AAPL", "IPO"]
    assert missing == []


def test_fetch_closes_handles_flat_single_ticker_frame(monkeypatch):
    frame = pd.DataFrame(
        {"Open": [1.0, 2.0, 3.0], "Close": [1.5, 2.5, 3.5], "Volume": [10, 10, 10]},
        index=DATES,
    )
    monkeypatch.setattr(provider, "_download", lambda *a, **k: frame)

    closes, missing = provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05")

    assert list(closes.columns) == ["AAPL"]
    assert closes["AAPL"].tolist() == [1.5, 2.5, 3.5]
    assert missing == []


def test_fetch_closes_retries_transient_failures(monkeypatch):
    attempts = []
    good = _yf_frame({"AAPL": [1.0, 2.0, 3.0]})

    def flaky(*a, **k):
        attempts.append(1)
        if len(attempts) < 3:
            raise YFRateLimitError("rate limited")
        return good

    monkeypatch.setattr(provider, "_download", flaky)
    sleeps, sleep = _recording_sleep()

    closes, missing = provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05", sleep=sleep)

    assert len(attempts) == 3
    assert sleeps == [2.0, 4.0]
    assert list(closes.columns) == ["AAPL"]
    assert missing == []


def test_fetch_closes_gives_up_after_max_attempts(monkeypatch):
    attempts = []

    def always_failing(*a, **k):
        attempts.append(1)
        raise ConnectionError("boom")

    monkeypatch.setattr(provider, "_download", always_failing)
    sleeps, sleep = _recording_sleep()

    with pytest.raises(provider.PriceDownloadError, match="after 3 attempts: boom"):
        provider.fetch_closes(
            ["AAPL"], "2026-11-01", "2026-11-05", max_attempts=3, sleep=sleep
        )
    assert len(attempts) == 3
    assert sleeps == [2.0, 4.0]


def test_fetch_closes_raises_when_every_ticker_is_empty(monkeypatch):
    frame = _yf_frame({"A": [float("nan")] * 3, "B": [float("nan")] * 3})
    monkeypatch.setattr(provider, "_download", lambda *a, **k: frame)

    with pytest.raises(provider.PriceDownloadError, match="no prices for any of the 2"):
        provider.fetch_closes(["A", "B"], "2026-11-01", "2026-11-05")


def test_fetch_closes_raises_on_empty_frame(monkeypatch):
    monkeypatch.setattr(provider, "_download", lambda *a, **k: pd.DataFrame())

    with pytest.raises(provider.PriceDownloadError, match="no prices"):
        provider.fetch_closes(["A"], "2026-11-01", "2026-11-05")


def test_fetch_closes_raises_on_unknown_layout(monkeypatch):
    columns = pd.MultiIndex.from_tuples([("OnlyOpen", "AAPL")], names=["Price", "Ticker"])
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=DATES)
    frame.columns = columns
    monkeypatch.setattr(provider, "_download", lambda *a, **k: frame)

    with pytest.raises(provider.PriceDownloadError, match="unexpected yfinance layout"):
        provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05")
