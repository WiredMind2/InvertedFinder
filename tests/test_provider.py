import logging

import numpy as np
import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

from inverted_finder import provider

DATES = pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04"])
RATE_LIMITED = ["['AAPL']: YFRateLimitError('Too Many Requests. Rate limited. Try after a while.')"]
UNKNOWN = ["1 Failed download:", "['NOPE_XYZ']: possibly delisted; no timezone found"]


def _yf_frame(closes: dict, dates=DATES) -> pd.DataFrame:
    """Shape yfinance returns for a list of tickers: (Price, Ticker) columns."""
    columns = pd.MultiIndex.from_tuples(
        [("Close", t) for t in closes], names=["Price", "Ticker"]
    )
    frame = pd.DataFrame(closes, index=dates)
    frame.columns = columns
    return frame


def _recording_sleep():
    sleeps = []
    return sleeps, sleeps.append


def _serve(frames: list, errors: list | None = None):
    """Patch target for `provider._download`: returns each frame in turn (the
    last one repeats) with the errors yfinance would have logged."""
    calls = []
    errors = errors or [[] for _ in frames]

    def fake_download(tickers, start, end):
        calls.append(list(tickers))
        index = min(len(calls) - 1, len(frames) - 1)
        return frames[index], errors[index]

    return calls, fake_download


def _no_sleep(*args, **kwargs):
    pass


# --- shape of the result ----------------------------------------------------

def test_rows_where_no_ticker_has_a_close_are_dropped_at_the_ends(monkeypatch):
    # 2026-12-03: Yahoo returned an empty row for that day at 21:00 New York time.
    dates = pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"])
    frame = _yf_frame({"AAPL": [np.nan, 100.0, 101.0, np.nan], "MSFT": [np.nan, 10.0, 11.0, np.nan]}, dates)

    monkeypatch.setattr(provider, "_download", _serve([frame])[1])

    closes, missing = provider.fetch_closes(["AAPL", "MSFT"], "2026-11-01", "2026-11-06")

    assert closes["AAPL"].tolist() == [100.0, 101.0]
    assert closes.index.tolist() == list(dates[1:3])
    assert missing == []


def test_a_day_without_prices_in_the_middle_is_kept(monkeypatch):
    frame = _yf_frame({"AAPL": [100.0, np.nan, 103.0]})  # removing it would join two returns into one
    monkeypatch.setattr(provider, "_download", _serve([frame])[1])

    closes, missing = provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05")

    assert closes["AAPL"].tolist()[:1] == [100.0] and np.isnan(closes["AAPL"].iloc[1])
    assert closes["AAPL"].tolist()[2:] == [103.0]
    assert len(closes) == 3


def test_fetch_closes_returns_wide_close_frame(monkeypatch):
    frame = _yf_frame({"MSFT": [100.0, 101.0, 102.0], "AAPL": [200.0, 201.0, 202.0]})
    calls, fake = _serve([frame])
    monkeypatch.setattr(provider, "_download", fake)

    closes, missing = provider.fetch_closes(["AAPL", "MSFT"], "2026-11-01", "2026-11-05")

    assert calls == [["AAPL", "MSFT"]]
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


def test_fetch_closes_drops_unknown_tickers_without_retrying(monkeypatch):
    # As observed live: an unknown symbol gets no Close column at all, and
    # yfinance only logs the reason instead of raising.
    calls, fake = _serve([_yf_frame({"AAPL": [1.0, 2.0, 3.0]})], [UNKNOWN])
    monkeypatch.setattr(provider, "_download", fake)
    sleeps, sleep = _recording_sleep()

    closes, missing = provider.fetch_closes(["AAPL", "NOPE_XYZ"], "2026-11-01", "2026-11-05", sleep=sleep)

    assert list(closes.columns) == ["AAPL"]
    assert missing == ["NOPE_XYZ"]
    assert len(calls) == 1
    assert sleeps == []


def test_fetch_closes_drops_all_nan_tickers(monkeypatch):
    frame = _yf_frame({"AAPL": [1.0, 2.0, 3.0], "HALT": [float("nan")] * 3})
    _, fake = _serve([frame])
    monkeypatch.setattr(provider, "_download", fake)

    closes, missing = provider.fetch_closes(["HALT", "AAPL"], "2026-11-01", "2026-11-05")

    assert list(closes.columns) == ["AAPL"]
    assert missing == ["HALT"]


def test_fetch_closes_keeps_tickers_with_partial_history(monkeypatch):
    frame = _yf_frame({"IPO": [float("nan"), 10.0, 11.0], "AAPL": [1.0, 2.0, 3.0]})
    _, fake = _serve([frame])
    monkeypatch.setattr(provider, "_download", fake)

    closes, missing = provider.fetch_closes(["AAPL", "IPO"], "2026-11-01", "2026-11-05")

    assert list(closes.columns) == ["AAPL", "IPO"]
    assert missing == []


def test_fetch_closes_handles_flat_single_ticker_frame(monkeypatch):
    frame = pd.DataFrame(
        {"Open": [1.0, 2.0, 3.0], "Close": [1.5, 2.5, 3.5], "Volume": [10, 10, 10]},
        index=DATES,
    )
    _, fake = _serve([frame])
    monkeypatch.setattr(provider, "_download", fake)

    closes, missing = provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05")

    assert list(closes.columns) == ["AAPL"]
    assert closes["AAPL"].tolist() == [1.5, 2.5, 3.5]
    assert missing == []


# --- more than one price field: the backtests' frozen history ----------------

def test_fetch_prices_returns_one_frame_per_field_on_the_same_tickers(monkeypatch):
    columns = [
        ("Open", "AAPL"), ("Open", "MSFT"), ("Open", "HALF"),
        ("Close", "AAPL"), ("Close", "MSFT"), ("Close", "HALF"),
    ]
    frame = pd.DataFrame(
        [[99.0, 9.9, 1.0, 100.0, 10.0, np.nan], [100.5, 10.9, np.nan, 101.0, 11.0, np.nan], [101.0, 12.4, np.nan, 102.0, 12.0, np.nan]],
        index=DATES, columns=pd.MultiIndex.from_tuples(columns, names=["Price", "Ticker"]),
    )
    monkeypatch.setattr(provider, "_download", _serve([frame])[1])

    prices, missing = provider.fetch_prices(["AAPL", "MSFT", "HALF"], "2026-11-01", "2026-11-05", ("Open", "Close"))

    assert set(prices) == {"Open", "Close"}
    assert list(prices["Open"].columns) == list(prices["Close"].columns) == ["AAPL", "MSFT"]  # HALF never closed: in neither
    assert missing == ["HALF"]
    assert prices["Open"]["MSFT"].tolist() == [9.9, 10.9, 12.4] and prices["Close"]["MSFT"].tolist() == [10.0, 11.0, 12.0]
    assert prices["Open"].index.equals(prices["Close"].index)


# --- rate limits: yfinance logs them instead of raising ---------------------

def test_download_captures_the_errors_yfinance_logs(monkeypatch, capsys):
    handlers_before = list(logging.getLogger("yfinance").handlers)

    def fake_yf_download(tickers, **kwargs):
        logging.getLogger("yfinance").error("['AAPL']: YFRateLimitError('Too Many Requests.')")
        return _yf_frame({"AAPL": [1.0, 2.0, 3.0]})

    monkeypatch.setattr(provider.yf, "download", fake_yf_download)

    frame, errors = provider._download(["AAPL"], "2026-11-01", "2026-11-05")

    assert errors == ["['AAPL']: YFRateLimitError('Too Many Requests.')"]
    assert "AAPL" in frame["Close"].columns
    assert logging.getLogger("yfinance").handlers == handlers_before
    # Attaching the capture must not silence what yfinance prints for failed symbols.
    assert capsys.readouterr().err == "['AAPL']: YFRateLimitError('Too Many Requests.')\n"


def test_rate_limited_tickers_are_retried_and_recovered(monkeypatch):
    good = _yf_frame({"AAPL": [1.0, 2.0, 3.0], "MSFT": [5.0, 5.5, 6.0]})
    calls, fake = _serve([_yf_frame({"MSFT": [5.0, 5.5, 6.0]}), _yf_frame({"AAPL": [1.0, 2.0, 3.0]})], [RATE_LIMITED, []])
    monkeypatch.setattr(provider, "_download", fake)
    sleeps, sleep = _recording_sleep()

    closes, missing = provider.fetch_closes(["AAPL", "MSFT"], "2026-11-01", "2026-11-05", sleep=sleep)

    assert calls == [["AAPL", "MSFT"], ["AAPL"]]
    assert sleeps == [2.0]
    assert list(closes.columns) == ["AAPL", "MSFT"]
    assert closes["AAPL"].tolist() == [1.0, 2.0, 3.0]
    assert missing == []


def test_every_ticker_rate_limited_then_recovered(monkeypatch):
    calls, fake = _serve([pd.DataFrame(), _yf_frame({"AAPL": [1.0, 2.0, 3.0]})], [RATE_LIMITED, []])
    monkeypatch.setattr(provider, "_download", fake)

    closes, missing = provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05", sleep=_no_sleep)

    assert len(calls) == 2
    assert isinstance(closes.index, pd.DatetimeIndex)
    assert closes["AAPL"].tolist() == [1.0, 2.0, 3.0]
    assert missing == []


def test_rate_limited_ticker_still_missing_after_all_attempts_warns(monkeypatch):
    good = _yf_frame({"MSFT": [5.0, 5.5, 6.0]})
    calls, fake = _serve([good], [RATE_LIMITED])
    monkeypatch.setattr(provider, "_download", fake)
    sleeps, sleep = _recording_sleep()

    with pytest.warns(UserWarning, match="Yahoo rate limit: 1 tickers still without data after 3 attempts"):
        closes, missing = provider.fetch_closes(
            ["AAPL", "MSFT"], "2026-11-01", "2026-11-05", max_attempts=3, sleep=sleep
        )

    assert calls == [["AAPL", "MSFT"], ["AAPL"], ["AAPL"]]
    assert sleeps == [2.0, 4.0]
    assert list(closes.columns) == ["MSFT"]
    assert missing == ["AAPL"]


def test_rate_limit_on_every_ticker_raises_a_clear_error(monkeypatch):
    calls, fake = _serve([pd.DataFrame()], [RATE_LIMITED])
    monkeypatch.setattr(provider, "_download", fake)

    with pytest.raises(provider.PriceDownloadError, match="rate-limited the download: all 2 tickers missing after 3 attempts"):
        provider.fetch_closes(["AAPL", "MSFT"], "2026-11-01", "2026-11-05", max_attempts=3, sleep=_no_sleep)
    assert len(calls) == 3


def test_a_raising_retry_round_counts_as_failed(monkeypatch):
    # First download rate-limited, the retry itself raises, the next one works.
    calls = []
    frames = [_yf_frame({"MSFT": [5.0, 5.5, 6.0]}), None, _yf_frame({"AAPL": [1.0, 2.0, 3.0]})]

    def fake_download(tickers, start, end):
        calls.append(list(tickers))
        frame = frames[min(len(calls) - 1, len(frames) - 1)]
        if frame is None:
            raise ConnectionError("socket closed")
        return frame, RATE_LIMITED if len(calls) == 1 else []

    monkeypatch.setattr(provider, "_download", fake_download)

    closes, missing = provider.fetch_closes(["AAPL", "MSFT"], "2026-11-01", "2026-11-05", sleep=_no_sleep)

    assert calls == [["AAPL", "MSFT"], ["AAPL"], ["AAPL"]]
    assert list(closes.columns) == ["AAPL", "MSFT"]
    assert missing == []


# --- exceptions that do escape, and empty results ---------------------------

def test_fetch_closes_retries_when_the_call_itself_raises(monkeypatch):
    calls = []
    good = _yf_frame({"AAPL": [1.0, 2.0, 3.0]})

    def flaky(tickers, start, end):
        calls.append(list(tickers))
        if len(calls) < 3:
            raise YFRateLimitError("rate limited")
        return good, []

    monkeypatch.setattr(provider, "_download", flaky)
    sleeps, sleep = _recording_sleep()

    closes, missing = provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05", sleep=sleep)

    assert len(calls) == 3
    assert sleeps == [2.0, 4.0]
    assert list(closes.columns) == ["AAPL"]
    assert missing == []


def test_fetch_closes_gives_up_after_max_attempts(monkeypatch):
    calls = []

    def always_failing(tickers, start, end):
        calls.append(list(tickers))
        raise ConnectionError("boom")

    monkeypatch.setattr(provider, "_download", always_failing)
    sleeps, sleep = _recording_sleep()

    with pytest.raises(provider.PriceDownloadError, match="after 3 attempts: boom"):
        provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05", max_attempts=3, sleep=sleep)
    assert len(calls) == 3
    assert sleeps == [2.0, 4.0]


def test_fetch_closes_raises_when_every_ticker_is_empty(monkeypatch):
    frame = _yf_frame({"A": [float("nan")] * 3, "B": [float("nan")] * 3})
    _, fake = _serve([frame], [UNKNOWN])
    monkeypatch.setattr(provider, "_download", fake)

    with pytest.raises(provider.PriceDownloadError, match="no prices for any of the 2"):
        provider.fetch_closes(["A", "B"], "2026-11-01", "2026-11-05")


def test_fetch_closes_raises_on_empty_frame(monkeypatch):
    _, fake = _serve([pd.DataFrame()], [UNKNOWN])
    monkeypatch.setattr(provider, "_download", fake)

    with pytest.raises(provider.PriceDownloadError, match="no prices"):
        provider.fetch_closes(["A"], "2026-11-01", "2026-11-05")


def test_fetch_closes_raises_on_unknown_layout(monkeypatch):
    columns = pd.MultiIndex.from_tuples([("OnlyOpen", "AAPL")], names=["Price", "Ticker"])
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=DATES)
    frame.columns = columns
    _, fake = _serve([frame])
    monkeypatch.setattr(provider, "_download", fake)

    with pytest.raises(provider.PriceDownloadError, match="unexpected yfinance layout"):
        provider.fetch_closes(["AAPL"], "2026-11-01", "2026-11-05")
