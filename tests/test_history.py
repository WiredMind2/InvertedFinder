import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

import run_backtest
from inverted_finder import config, history, provider, universe

TODAY = date(2026, 12, 4)
DAYS = pd.bdate_range(end="2026-12-03", periods=8)  # the day before TODAY is the last session
FIRST_DAY = f"{DAYS[0]:%Y-%m-%d}"
CACHE = (
    "Symbol,Security,GICS Sector,Date added\n"
    "AAPL,Apple Inc.,Information Technology,1982-05-01\n"
    "MSFT,Microsoft,Information Technology,1999-01-01\n"
    "NEW,New Co,Financials,not a date\n"
)
GIVEN = ["AAPL", "MSFT", "NEW", "SPY", "BIL"]  # what the fake Yahoo answers, in the order asked


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SP500_CACHE", tmp_path / "sp500.csv")
    (tmp_path / "sp500.csv").write_text(CACHE, encoding="utf-8")
    return tmp_path


def _fake_yahoo(calls: list | None = None):
    """Prices for every ticker but NOPE, stamped with a time zone as Yahoo stamps them."""

    def fetch(tickers, start, end, fields):
        if calls is not None:
            calls.append((list(tickers), start, end, fields))
        kept = [t for t in tickers if t != "NOPE"]
        size = (len(DAYS), len(kept))
        close = pd.DataFrame(
            100.0 * np.cumprod(1.0 + np.random.default_rng(1).normal(0.0, 0.01, size), axis=0),
            index=DAYS.tz_localize("America/New_York"),
            columns=kept,
        )
        open_ = close * (1.0 + np.random.default_rng(2).normal(0.0, 0.002, size))
        return {"Open": open_, "Close": close}, ["NOPE"] if "NOPE" in tickers else []

    return fetch


def _corrupt(path) -> None:
    with open(history._archive_of(path), "ab") as handle:
        handle.write(b"one more line\n")


def test_the_history_is_frozen_to_the_day_before_today_with_a_manifest(data_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(universe, "load_sp500", lambda refresh=False: ["NEW", "NOPE", "AAPL", "MSFT"])

    manifest_path, missing = history.freeze_history(data_dir, today=TODAY, fetch=_fake_yahoo(calls))

    assert calls == [(["NEW", "NOPE", "AAPL", "MSFT", "SPY", "BIL"], "2007-01-01", "2026-12-04", ("Open", "Close"))]
    assert missing == ["NOPE"]
    assert manifest_path == data_dir / "backtest_history_2026-12-04.json"
    assert history._archive_of(manifest_path).is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["frozen_on"] == "2026-12-04"
    assert manifest["first_day"] == FIRST_DAY and manifest["last_day"] == "2026-12-03" and manifest["days"] == 8
    assert manifest["missing"] == ["NOPE"]
    assert manifest["tickers"] == ["NEW", "AAPL", "MSFT", "SPY", "BIL"]  # as asked, minus the one Yahoo did not give
    assert manifest["sha256"] == history.sha256_of(history._archive_of(manifest_path))
    assert manifest["members"]["AAPL"] == {
        "security": "Apple Inc.", "sector": "Information Technology", "joined": "1982-05-01"
    }
    assert manifest["members"]["NEW"]["joined"] is None  # an unreadable joining date: never a member
    assert list(data_dir.glob("*.tmp")) == []


def test_a_frozen_history_loads_back_unchanged_with_its_members_by_ticker(data_dir):
    path, _ = history.freeze_history(data_dir, today=TODAY, fetch=_fake_yahoo())
    prices, _ = _fake_yahoo()(GIVEN + ["NOPE"], "2007-01-01", "2026-12-04", ("Open", "Close"))

    loaded = history.load_history(path)

    for field, frame in (("open", "Open"), ("close", "Close")):
        got = getattr(loaded, field)
        assert list(got.columns) == GIVEN
        assert got.index.equals(DAYS) and str(got.index.tz) == "None"  # plain trading days
        np.testing.assert_allclose(got.to_numpy(), prices[frame].to_numpy())
    assert loaded.frozen_on == "2026-12-04" and loaded.path.name == "backtest_history_2026-12-04.csv.gz"
    assert list(loaded.members.index) == ["AAPL", "MSFT", "NEW"]  # looked up by ticker, whatever the price order
    assert loaded.members.loc["MSFT", "joined"] == pd.Timestamp("1999-01-01")
    assert loaded.members.loc["NEW", "sector"] == "Financials" and pd.isna(loaded.members.loc["NEW", "joined"])


def test_a_history_that_changed_after_freezing_is_refused(data_dir):
    path, _ = history.freeze_history(data_dir, today=TODAY, fetch=_fake_yahoo())
    _corrupt(path)

    with pytest.raises(history.HistoryError, match="changed since it was frozen"):
        history.load_history(path)


def test_a_failed_download_leaves_nothing_behind(data_dir):
    def failing(tickers, start, end, fields):
        raise provider.PriceDownloadError("Yahoo download failed after 4 attempts: timeout")

    with pytest.raises(provider.PriceDownloadError):
        history.freeze_history(data_dir, today=TODAY, fetch=failing)

    assert list(data_dir.glob("backtest_history*")) == []


def test_the_newest_history_is_used_and_a_lost_file_is_skipped(data_dir):
    first, _ = history.freeze_history(data_dir, today=date(2026, 11, 30), fetch=_fake_yahoo())
    second, _ = history.freeze_history(data_dir, today=TODAY, fetch=_fake_yahoo())

    assert history.latest_history(data_dir) == second
    history._archive_of(second).unlink()
    assert history.latest_history(data_dir) == first
    assert history.manifest_of(str(history._archive_of(first))) == first and history.manifest_of(first) == first


def test_the_member_table_with_joining_dates_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SP500_CACHE", tmp_path / "missing.csv")
    monkeypatch.setattr(universe, "load_sp500", lambda refresh=False: ["AAPL", "MSFT"])

    with pytest.raises(history.HistoryError, match="joining dates and sectors"):
        history.freeze_history(tmp_path, today=TODAY, fetch=_fake_yahoo())
    assert list(tmp_path.glob("backtest_history*")) == []


def test_run_backtest_download_freezes_and_describes_the_history(data_dir, monkeypatch, capsys):
    monkeypatch.setattr(provider, "fetch_prices", _fake_yahoo())
    monkeypatch.setattr(universe, "load_sp500", lambda refresh=False: ["AAPL", "MSFT", "NEW", "NOPE"])

    assert run_backtest.main(["--download"]) == 0

    out, err = capsys.readouterr()
    assert f"8 trading days from {FIRST_DAY} to 2026-12-03, 5 tickers, 3 members (2 with a joining date)" in out
    assert "Yahoo returned no prices for 1 ticker(s): NOPE" in err
    assert history.latest_history(data_dir) is not None


def test_run_backtest_downloads_a_history_when_none_is_frozen(data_dir, monkeypatch, capsys):
    monkeypatch.setattr(provider, "fetch_prices", _fake_yahoo())

    assert run_backtest.main([]) == 0

    out, _ = capsys.readouterr()
    assert out.startswith("No frozen history in data/: downloading one now")
    assert "No book to form between 2009-12 and 2026-10: the history is too short." in out
    assert history.latest_history(data_dir) is not None


def test_run_backtest_reports_a_damaged_history_and_exits_non_zero(data_dir, capsys):
    path, _ = history.freeze_history(data_dir, today=TODAY, fetch=_fake_yahoo())
    _corrupt(path)

    assert run_backtest.main(["--history", str(history._archive_of(path))]) == 1

    assert "error: the history file" in capsys.readouterr().err
