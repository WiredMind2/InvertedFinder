import re
import warnings
from datetime import date

import pandas as pd
import pytest

from helpers import gbm_returns, make_closes
from inverted_finder import analytics, cli, provider, universe

OUT = "pairs.csv"


def _seed(ticker: str) -> int:
    return sum(map(ord, ticker))


@pytest.fixture
def fake_market(monkeypatch):
    """Serve seeded closes for any ticker list, offline. SH is SPY's exact
    negative so the pipeline has a known answer; `calls` records each request."""
    calls = []

    def fake_download(tickers, start, end, **kwargs):
        calls.append(list(tickers))
        returns = {}
        for ticker in tickers:
            if ticker == "SH" and "SPY" in tickers:
                returns[ticker] = -returns["SPY"]
            else:
                returns[ticker] = gbm_returns(_seed(ticker), 400)
        closes = make_closes(returns, start=pd.Timestamp(start).strftime("%Y-%m-%d"))
        closes.columns = pd.MultiIndex.from_tuples(
            [("Close", ticker) for ticker in tickers], names=["Price", "Ticker"]
        )
        return closes

    monkeypatch.setattr(provider, "_download", fake_download)
    return calls


@pytest.fixture
def no_sp500_download(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("the S&P 500 list must not be downloaded")

    monkeypatch.setattr(universe, "load_sp500", _blocked)


def _shown(stdout: str) -> tuple[int, int]:
    match = re.search(r"Showing ([\d,]+) of ([\d,]+) qualifying pairs", stdout)
    assert match, "summary line missing"
    to_int = lambda text: int(text.replace(",", ""))
    return to_int(match.group(1)), to_int(match.group(2))


# --- help and option parsing ------------------------------------------------

def test_help_lists_every_option_with_defaults(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])

    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    for option in [
        "--universe", "--tickers", "--refresh-universe", "--lookback", "--recent",
        "--top", "--min-periods", "--min-abs-corr", "--stable-only", "--out",
    ]:
        assert option in text, option
    assert re.search(r"--lookback LOOKBACK\s+daily returns in the ranking window \(default: 126\)", text)
    assert re.search(r"--top TOP\s+pairs to print and write \(default: 25\)", text)
    assert f"(default: {cli.DEFAULT_OUT})" in text


def test_fetch_window_covers_two_lookbacks():
    start, end = cli.fetch_window(126, today=date(2026, 12, 3))

    assert (date(2026, 12, 3) - date.fromisoformat(start)).days == 413
    assert end == "2026-12-04"


def test_tickers_and_universe_are_mutually_exclusive(fake_market):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--tickers", "SPY,SH", "--universe", "sp500", "--out", OUT])

    assert exit_info.value.code == 2
    assert fake_market == []


# --- end to end on the fake market ------------------------------------------

def test_tickers_option_skips_the_sp500_list(fake_market, no_sp500_download, tmp_path, capsys):
    out = tmp_path / OUT

    code = cli.main(["--tickers", "SPY,SH,AAPL,MSFT,XOM,JPM", "--out", str(out)])

    stdout = capsys.readouterr().out
    assert code == 0
    assert fake_market == [["SPY", "SH", "AAPL", "MSFT", "XOM", "JPM"]]
    assert "Universe: 6 of 6 tickers have prices" in stdout
    assert "Yahoo daily adjusted closes" in stdout
    back = pd.read_csv(out)
    shown, _ = _shown(stdout)
    assert len(back) == shown <= 25
    assert back["rank"].tolist() == list(range(1, len(back) + 1))
    assert set(back["ticker_a"]) | set(back["ticker_b"]) <= {"SPY", "SH", "AAPL", "MSFT", "XOM", "JPM"}


def test_known_answer_pair_ranks_first(fake_market, no_sp500_download, tmp_path, capsys):
    out = tmp_path / OUT

    code = cli.main(["--tickers", "SPY,SH,AAPL,MSFT,XOM,JPM", "--out", str(out)])

    stdout = capsys.readouterr().out
    assert code == 0
    first = pd.read_csv(out).iloc[0]
    assert first["rank"] == 1
    assert (first["ticker_a"], first["ticker_b"]) == ("SH", "SPY")
    assert first["corr"] <= -0.999999
    assert first["stable"]
    lines = stdout.splitlines()
    # Universe line, Prices line, table header, ruler, then the first row.
    assert lines[2].split()[:3] == ["#", "A", "B"]
    assert lines[4].split()[:3] == ["1", "SH", "SPY"]


def test_default_universe_is_the_sp500(fake_market, monkeypatch, tmp_path):
    loaded = []
    monkeypatch.setattr(universe, "load_sp500", lambda refresh=False: loaded.append(refresh) or ["AAPL", "MSFT", "XOM", "JPM"])
    monkeypatch.chdir(tmp_path)

    code = cli.main(["--out", OUT])

    assert code == 0
    assert loaded == [False]
    assert fake_market == [["AAPL", "MSFT", "XOM", "JPM"]]
    assert (tmp_path / OUT).exists()


def test_refresh_universe_is_passed_through(fake_market, monkeypatch, tmp_path):
    loaded = []
    monkeypatch.setattr(universe, "load_sp500", lambda refresh=False: loaded.append(refresh) or ["AAPL", "MSFT", "XOM"])
    monkeypatch.chdir(tmp_path)

    assert cli.main(["--refresh-universe", "--out", OUT]) == 0

    assert loaded == [True]


def test_universe_file_option(fake_market, no_sp500_download, tmp_path):
    tickers_file = tmp_path / "mine.csv"
    tickers_file.write_text("Ticker,Name\nxom, Exxon\njpm, JPMorgan\n", encoding="utf-8")

    code = cli.main(["--universe", str(tickers_file), "--out", str(tmp_path / OUT)])

    assert code == 0
    assert fake_market == [["XOM", "JPM"]]


def test_out_parents_are_created(fake_market, no_sp500_download, tmp_path):
    out = tmp_path / "a" / "b" / "pairs.csv"

    assert cli.main(["--tickers", "SPY,SH", "--out", str(out)]) == 0

    assert out.exists()


def test_printed_count_matches_the_csv_and_top(fake_market, no_sp500_download, tmp_path, capsys):
    out = tmp_path / OUT

    assert cli.main(["--tickers", "AAPL,MSFT,XOM,JPM", "--top", "2", "--out", str(out)]) == 0

    stdout = capsys.readouterr().out
    shown, qualifying = _shown(stdout)
    assert shown == 2
    assert qualifying >= 2
    assert len(pd.read_csv(out)) == shown


def test_min_abs_corr_and_stable_only_narrow_the_output(fake_market, no_sp500_download, tmp_path, capsys):
    base = tmp_path / "base.csv"
    narrow = tmp_path / "narrow.csv"
    tickers = "SPY,SH,AAPL,MSFT,XOM,JPM"

    assert cli.main(["--tickers", tickers, "--out", str(base)]) == 0
    capsys.readouterr()
    assert cli.main(["--tickers", tickers, "--min-abs-corr", "0.5", "--stable-only", "--out", str(narrow)]) == 0

    stdout = capsys.readouterr().out
    narrowed = pd.read_csv(narrow)
    assert len(narrowed) <= len(pd.read_csv(base))
    assert (narrowed["corr"] <= -0.5).all()
    assert narrowed["stable"].all()
    assert narrowed["rank"].tolist() == list(range(1, len(narrowed) + 1))
    assert f"Showing {len(narrowed)} of {len(narrowed)} qualifying pairs" in stdout


def test_no_qualifying_pairs_prints_a_message_and_exits_zero(monkeypatch, tmp_path, capsys):
    same_everywhere = gbm_returns(1, 400)

    def fake_download(tickers, start, end, **kwargs):
        closes = make_closes({t: same_everywhere for t in tickers}, start="2025-01-02")
        closes.columns = pd.MultiIndex.from_tuples(
            [("Close", ticker) for ticker in tickers], names=["Price", "Ticker"]
        )
        return closes

    monkeypatch.setattr(provider, "_download", fake_download)
    out = tmp_path / OUT

    code = cli.main(["--tickers", "AAPL,MSFT,XOM", "--out", str(out)])

    stdout = capsys.readouterr().out
    assert code == 0
    assert "No pairs qualify with these settings." in stdout
    assert "Showing 0 of 0 qualifying pairs" in stdout
    back = pd.read_csv(out)
    assert list(back.columns) == analytics.REPORT_COLUMNS
    assert back.empty


def test_missing_tickers_are_reported(monkeypatch, no_sp500_download, tmp_path, capsys):
    def fake_fetch(tickers, start, end):
        closes = make_closes({t: gbm_returns(_seed(t), 400) for t in tickers if t != "NOPE"})
        return closes, ["NOPE"]

    monkeypatch.setattr(provider, "fetch_closes", fake_fetch)

    assert cli.main(["--tickers", "AAPL,MSFT,NOPE", "--out", str(tmp_path / OUT)]) == 0

    stdout = capsys.readouterr().out
    assert "Universe: 2 of 3 tickers have prices (1 without data: NOPE)" in stdout


# --- failure paths ----------------------------------------------------------

def test_download_failure_exits_non_zero_with_one_line(fake_market, monkeypatch, capsys):
    def failing_fetch(tickers, start, end):
        raise provider.PriceDownloadError("Yahoo download failed after 4 attempts: rate limited")

    monkeypatch.setattr(provider, "fetch_closes", failing_fetch)

    code = cli.main(["--tickers", "SPY,SH", "--out", OUT])

    err = capsys.readouterr().err
    assert code == 1
    assert err.splitlines() == ["error: Yahoo download failed after 4 attempts: rate limited"]
    assert "Traceback" not in err
    assert fake_market == []


def test_missing_universe_file_exits_non_zero(no_sp500_download, fake_market, capsys):
    code = cli.main(["--universe", "does-not-exist.txt", "--out", OUT])

    err = capsys.readouterr().err
    assert code == 1
    assert len(err.splitlines()) == 1
    assert err.startswith("error: ")
    assert "does-not-exist.txt" in err
    assert fake_market == []


def test_too_few_tickers_exits_non_zero(fake_market, capsys):
    code = cli.main(["--tickers", "AAPL", "--out", OUT])

    err = capsys.readouterr().err
    assert code == 1
    assert err.splitlines() == ["error: need 2 tickers with 60 returns in the window, got 1"]


def test_warnings_print_as_one_line(monkeypatch, fake_market, capsys, tmp_path):
    def warning_load(refresh=False):
        warnings.warn("S&P 500 download failed (boom); using the committed snapshot from 2026-12-03")
        return ["AAPL", "MSFT"]

    monkeypatch.setattr(universe, "load_sp500", warning_load)
    monkeypatch.setattr(warnings, "showwarning", warnings.showwarning)  # restored after the test
    monkeypatch.chdir(tmp_path)

    assert cli.main(["--out", OUT]) == 0

    err = capsys.readouterr().err
    assert err.splitlines() == [
        "warning: S&P 500 download failed (boom); using the committed snapshot from 2026-12-03"
    ]
