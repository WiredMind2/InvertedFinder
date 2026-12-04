import json
import re
import warnings
from datetime import date

import pandas as pd
import pytest

from helpers import gbm_returns, make_closes
from inverted_finder import analytics, cli, config, lagged, provider, universe

OUT = "pairs.csv"


def _seed(ticker: str) -> int:
    return sum(map(ord, ticker))


def _yf_shaped(closes: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    closes = closes.copy()
    closes.columns = pd.MultiIndex.from_tuples(
        [("Close", ticker) for ticker in tickers], names=["Price", "Ticker"]
    )
    return closes


@pytest.fixture
def fake_market(monkeypatch):
    """Serve seeded closes for any ticker list, offline. SH is SPY's exact
    negative (a known inverse pair) and FOLL follows LEAD by three days (a
    known delayed pair); `calls` records each request."""
    calls = []

    def fake_download(tickers, start, end, **kwargs):
        calls.append(list(tickers))
        returns = {}
        for ticker in tickers:
            if ticker == "SH" and "SPY" in tickers:
                returns[ticker] = -returns["SPY"]
            elif ticker == "FOLL" and "LEAD" in tickers:
                follower = gbm_returns(_seed("FOLL noise"), 400, vol=0.0044)
                follower[3:] += 0.9 * returns["LEAD"][:-3]
                returns[ticker] = follower
            else:
                returns[ticker] = gbm_returns(_seed(ticker), 400)
        closes = make_closes(returns, start=pd.Timestamp(start).strftime("%Y-%m-%d"))
        return _yf_shaped(closes, list(tickers)), []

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
    flat = " ".join(capsys.readouterr().out.split())  # help text wraps with the terminal width
    for option in [
        "--universe", "--tickers", "--refresh-universe", "--mode", "--max-lag", "--lookback",
        "--recent", "--top", "--min-periods", "--min-abs-corr", "--min-edge", "--min-prior",
        "--stable-only", "--out",
    ]:
        assert option in flat, option
    assert "--lookback LOOKBACK daily returns in the ranking window (default: 126)" in flat
    assert "--top TOP pairs to print and write (default: 25)" in flat
    assert "--max-lag MAX_LAG lagged mode: largest delay tried, in trading days (default: 5)" in flat
    assert "--min-edge MIN_EDGE" in flat and "(default: 0.0)" in flat
    assert "--min-prior MIN_PRIOR" in flat
    assert "--mode {inverse,lagged}" in flat
    assert "(default 0.0)" in flat and "(default 0.3)" in flat  # --min-abs-corr, per mode
    assert "(default: data/inverse_pairs.csv, or data/lagged_pairs.csv in lagged mode, in the project folder)" in flat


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
    header_at = next(i for i, line in enumerate(lines) if line.split()[:3] == ["#", "A", "B"])
    assert lines[header_at + 2].split()[:3] == ["1", "SH", "SPY"]


def test_default_universe_is_the_sp500(fake_market, monkeypatch, tmp_path):
    loaded = []
    monkeypatch.setattr(universe, "load_sp500", lambda refresh=False: loaded.append(refresh) or ["AAPL", "MSFT", "XOM", "JPM"])
    monkeypatch.chdir(tmp_path)

    code = cli.main(["--out", OUT])

    assert code == 0
    assert loaded == [False]
    assert fake_market == [["AAPL", "MSFT", "XOM", "JPM"]]
    assert (tmp_path / OUT).exists()


def test_default_out_lives_in_the_project_data_folder(fake_market, monkeypatch, tmp_path):
    assert cli.DEFAULT_OUT == config.DATA_DIR / "inverse_pairs.csv"
    assert cli.DEFAULT_OUT.is_absolute()
    monkeypatch.setattr(cli, "DEFAULT_OUT", tmp_path / "default.csv")

    assert cli.main(["--tickers", "SPY,SH"]) == 0

    assert (tmp_path / "default.csv").exists()


def test_refresh_universe_is_passed_through(fake_market, monkeypatch, tmp_path):
    loaded = []
    monkeypatch.setattr(universe, "load_sp500", lambda refresh=False: loaded.append(refresh) or ["AAPL", "MSFT", "XOM"])

    assert cli.main(["--refresh-universe", "--out", str(tmp_path / OUT)]) == 0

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
        return _yf_shaped(closes, list(tickers)), []

    monkeypatch.setattr(provider, "_download", fake_download)
    out = tmp_path / OUT

    code = cli.main(["--tickers", "AAPL,MSFT,XOM", "--out", str(out)])

    stdout = capsys.readouterr().out
    assert code == 0
    assert "No pairs qualify with these settings." in stdout
    assert "Showing 0 of 0 qualifying pairs" in stdout
    assert "Sidak threshold for 3 tests" in stdout  # pairs were tested, none qualify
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


def test_intraday_note_only_while_the_us_session_is_open():
    closes = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.to_datetime(["2026-12-02", "2026-12-03"]))

    def at(clock: str):
        return pd.Timestamp(f"2026-12-03 {clock}", tz="America/New_York")

    assert cli.intraday_note(closes, now=at("14:00")) == "; last bar is today's, still forming"
    assert cli.intraday_note(closes, now=at("17:00")) == ""
    stale = pd.DataFrame({"A": [1.0]}, index=pd.to_datetime(["2026-12-02"]))
    assert cli.intraday_note(stale, now=at("14:00")) == ""


def test_missing_business_days_after_the_last_close():
    days = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"]  # Monday to Thursday
    closes = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]}, index=pd.to_datetime(days))

    def at(clock):
        return pd.Timestamp(clock, tz="America/New_York")

    assert cli.missing_days(closes.iloc[:-1], now=at("2026-12-03 21:00")) == ["2026-12-03"]
    assert cli.missing_days(closes.iloc[:-1], now=at("2026-12-03 10:00")) == []  # today's bar has not closed
    assert cli.missing_days(closes.iloc[:-1], now=at("2026-12-07 21:00")) == [
        "2026-12-03", "2026-12-04", "2026-12-07",
    ]
    assert cli.missing_days(closes.iloc[:-1], now=at("2026-12-05 12:00")) == ["2026-12-03", "2026-12-04"]
    assert cli.missing_days(closes, now=at("2026-12-03 21:00")) == []


def test_warns_when_business_days_after_the_last_close_have_no_prices(
    monkeypatch, no_sp500_download, capsys, tmp_path
):
    closes = make_closes({"AAPL": gbm_returns(1, 300), "MSFT": gbm_returns(2, 300)}, start="2025-01-02")
    closes = closes.loc[:"2026-01-06"]
    monkeypatch.setattr(provider, "fetch_closes", lambda tickers, start, end: (closes[list(tickers)], []))

    assert cli.main(["--tickers", "AAPL,MSFT", "--out", str(tmp_path / OUT)]) == 0

    days = cli.missing_days(closes)
    assert days
    unit = "business day" if len(days) == 1 else "business days"
    assert capsys.readouterr().err.splitlines() == [
        f"warning: Yahoo returned no prices for {len(days)} {unit} ending {days[-1]}; the scan ends on 2026-01-06"
    ]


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


@pytest.mark.parametrize(
    "option, message",
    [
        ("--lookback 0", "lookback must be at least 1"),
        ("--recent 0", "recent must be at least 1"),
        ("--min-periods 200", "min_periods (200) cannot exceed lookback (126)"),
        ("--min-abs-corr 1.5", "min_abs_corr must be between 0 and 1"),
    ],
)
def test_bad_parameters_exit_with_a_one_line_error(fake_market, capsys, option, message):
    flag, value = option.split()

    code = cli.main(["--tickers", "SPY,SH,AAPL", flag, value, "--out", OUT])

    assert code == 1
    assert capsys.readouterr().err.splitlines() == [f"error: {message}"]


# --- warnings ---------------------------------------------------------------

def test_warnings_print_as_one_line_and_the_hook_is_restored(monkeypatch, fake_market, capsys, tmp_path):
    def warning_load(refresh=False):
        warnings.warn("S&P 500 download failed (boom); using the committed snapshot from 2026-12-03")
        return ["AAPL", "MSFT"]

    monkeypatch.setattr(universe, "load_sp500", warning_load)
    hook_before = warnings.showwarning

    assert cli.main(["--out", str(tmp_path / OUT)]) == 0

    err = capsys.readouterr().err
    assert err.splitlines() == [
        "warning: S&P 500 download failed (boom); using the committed snapshot from 2026-12-03"
    ]
    assert warnings.showwarning is hook_before


def test_rate_limit_warning_reaches_the_user(monkeypatch, no_sp500_download, capsys, tmp_path):
    def limited_fetch(tickers, start, end):
        closes = make_closes({t: gbm_returns(_seed(t), 400) for t in tickers if t != "AAPL"})
        closes.index = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=len(closes))
        warnings.warn("Yahoo rate limit: 1 tickers still without data after 4 attempts")
        return closes, ["AAPL"]

    monkeypatch.setattr(provider, "fetch_closes", limited_fetch)

    assert cli.main(["--tickers", "SPY,SH,AAPL", "--out", str(tmp_path / OUT)]) == 0

    captured = capsys.readouterr()
    assert captured.err.splitlines() == ["warning: Yahoo rate limit: 1 tickers still without data after 4 attempts"]
    assert "1 without data: AAPL" in captured.out


# --- delayed mode -----------------------------------------------------------

LAGGED_TICKERS = "LEAD,FOLL,AAPL,MSFT,XOM"


def test_lagged_mode_ranks_a_planted_follower_first(fake_market, no_sp500_download, tmp_path, capsys):
    out = tmp_path / OUT

    code = cli.main(["--mode", "lagged", "--tickers", LAGGED_TICKERS, "--out", str(out)])

    stdout = capsys.readouterr().out
    back = pd.read_csv(out)
    assert code == 0
    assert list(back.columns) == lagged.LAG_COLUMNS
    assert (back.iloc[0]["leader"], back.iloc[0]["follower"], back.iloc[0]["lag_days"]) == ("LEAD", "FOLL", 3)
    lines = stdout.splitlines()
    header_at = next(i for i, line in enumerate(lines) if line.split()[:4] == ["#", "leader", "follower", "days"])
    assert len(lines[header_at].split()) == 15
    assert lines[header_at + 2].split()[:4] == ["1", "LEAD", "FOLL", "3"]
    assert "Delayed pairs: 100 leader-follower-lag correlations tested (lags 1 to 5) across 5 tickers" in stdout
    assert "Sidak threshold for 100 tests" in stdout
    assert (
        "Chance check: skipped, fewer than 10 tickers (the copy would reuse the pair's own returns)" in stdout
    )
    assert re.search(
        r"Of the \d+ shown: stable \d+ \(50% by chance\); same sign and prior strength >= 0\.20: "
        r"\d+ \(at most about [\d.]+ by chance\)",
        stdout,
    )
    assert "Ranking window:" in stdout and "Prior window for stab:" in stdout


def test_lagged_footer_reports_the_chance_check_with_enough_tickers(fake_market, no_sp500_download, tmp_path, capsys):
    tickers = LAGGED_TICKERS + ",T1,T2,T3,T4,T5,T6,T7"  # 12 tickers

    assert cli.main(["--mode", "lagged", "--tickers", tickers, "--out", str(tmp_path / OUT)]) == 0

    stdout = capsys.readouterr().out
    assert re.search(
        r"Chance check: \d+ pairs pass the strength 0\.30 and edge filters; about [\d.]+ would pass in a copy "
        r"of the same returns with no timing link between tickers",
        stdout,
    )


def test_default_mode_is_unchanged(fake_market, no_sp500_download, tmp_path, capsys):
    out = tmp_path / OUT

    assert cli.main(["--tickers", "SPY,SH,AAPL", "--out", str(out)]) == 0

    stdout = capsys.readouterr().out
    assert list(pd.read_csv(out).columns) == analytics.REPORT_COLUMNS
    assert "Pairs tested:" in stdout
    assert "Delayed pairs:" not in stdout
    assert "leader" not in stdout


def test_lagged_default_min_abs_corr_is_point_three(fake_market, no_sp500_download, tmp_path):
    default_out, lower_out = tmp_path / "default.csv", tmp_path / "lower.csv"

    assert cli.main(["--mode", "lagged", "--tickers", LAGGED_TICKERS, "--out", str(default_out)]) == 0
    assert cli.main(
        ["--mode", "lagged", "--tickers", LAGGED_TICKERS, "--min-abs-corr", "0.0", "--out", str(lower_out)]
    ) == 0

    default = pd.read_csv(default_out)
    assert len(default) >= 1
    assert (default["strength"] >= 0.3).all()
    assert len(pd.read_csv(lower_out)) > len(default)


def test_lagged_stable_only_and_min_prior(fake_market, no_sp500_download, tmp_path):
    tickers = "LEAD,FOLL,AAPL,MSFT,XOM"
    paths = {"base": tmp_path / "base.csv", "stable": tmp_path / "stable.csv", "prior": tmp_path / "prior.csv"}
    extras = {"base": [], "stable": ["--stable-only"], "prior": ["--min-prior", "0.5"]}
    for name, path in paths.items():
        assert cli.main(["--mode", "lagged", "--tickers", tickers, "--out", str(path), *extras[name]]) == 0

    base = pd.read_csv(paths["base"])
    stable = pd.read_csv(paths["stable"])
    prior = pd.read_csv(paths["prior"])
    planted = (stable["leader"] == "LEAD") & (stable["follower"] == "FOLL")
    assert len(base) >= 1 and len(stable) >= 1
    assert planted.any()  # the planted pair held in both windows
    assert stable["stable"].all()
    assert len(prior) == 1
    assert (prior["leader"] == "LEAD").all() and (prior["follower"] == "FOLL").all()
    assert prior["stable"].all()
    assert (prior["corr_lag_prior_rank"].abs() >= 0.5).all()
    assert len(stable) <= len(base) and len(prior) <= len(base)


def test_each_mode_writes_its_own_default_csv(fake_market, no_sp500_download, monkeypatch, tmp_path):
    assert cli.DEFAULT_OUT == config.DATA_DIR / "inverse_pairs.csv"
    assert cli.DEFAULT_OUT_LAGGED == config.DATA_DIR / "lagged_pairs.csv"
    monkeypatch.setattr(cli, "DEFAULT_OUT", tmp_path / "inverse_default.csv")
    monkeypatch.setattr(cli, "DEFAULT_OUT_LAGGED", tmp_path / "lagged_default.csv")

    assert cli.main(["--mode", "lagged", "--tickers", LAGGED_TICKERS]) == 0
    assert cli.main(["--tickers", "SPY,SH,AAPL"]) == 0

    assert list(pd.read_csv(tmp_path / "lagged_default.csv").columns) == lagged.LAG_COLUMNS
    assert list(pd.read_csv(tmp_path / "inverse_default.csv").columns) == analytics.REPORT_COLUMNS


def test_lagged_rejects_impossible_max_lag(fake_market, capsys):
    for value, message in (
        ("0", "max_lag must be at least 1"),
        ("300", "max_lag (300) is too large for lookback (126) and min_periods (60)"),
    ):
        code = cli.main(["--mode", "lagged", "--tickers", LAGGED_TICKERS, "--max-lag", value, "--out", OUT])

        assert code == 1
        assert capsys.readouterr().err.splitlines() == [f"error: {message}"]
    assert fake_market == []  # rejected before anything is downloaded


@pytest.mark.parametrize("option", ["--max-lag 3", "--min-edge 0.1"])
def test_lagged_only_options_are_rejected_in_inverse_mode(fake_market, capsys, option):
    flag, value = option.split()

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--tickers", "SPY,SH", flag, value, "--out", OUT])

    assert exit_info.value.code == 2
    assert "--max-lag and --min-edge apply to --mode lagged" in capsys.readouterr().err
    assert fake_market == []


@pytest.mark.parametrize(
    "mode, option, message",
    [
        ("lagged", "--min-abs-corr 1.5", "min_abs_corr must be between 0 and 1"),
        ("lagged", "--min-edge 2", "min_edge must be between 0 and 1"),
        ("lagged", "--min-prior -0.1", "min_prior must be between 0 and 1"),
        ("inverse", "--min-prior 2", "min_prior must be between 0 and 1"),
    ],
)
def test_out_of_range_thresholds_are_rejected_before_the_download(fake_market, capsys, mode, option, message):
    flag, value = option.split()

    code = cli.main(["--mode", mode, "--tickers", LAGGED_TICKERS, flag, value, "--out", OUT])

    assert code == 1
    assert capsys.readouterr().err.splitlines() == [f"error: {message}"]
    assert fake_market == []


def test_unknown_mode_is_a_usage_error(fake_market):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--mode", "sideways", "--out", OUT])

    assert exit_info.value.code == 2
    assert fake_market == []


def test_min_prior_in_inverse_mode(fake_market, no_sp500_download, tmp_path):
    out = tmp_path / OUT

    assert cli.main(["--tickers", "SPY,SH,AAPL,MSFT", "--min-prior", "0.5", "--out", str(out)]) == 0

    back = pd.read_csv(out)
    assert back["stable"].all()
    assert (back["corr_prior"].abs() >= 0.5).all()
    assert {"SH", "SPY"} <= set(back["ticker_a"]) | set(back["ticker_b"])


# --- files a scan leaves besides its top rows ---------------------------------

@pytest.mark.parametrize(
    "mode, columns, tickers, tested",
    [("inverse", analytics.REPORT_COLUMNS, "SPY,SH,AAPL,MSFT,XOM", 10),
     ("lagged", lagged.LAG_COLUMNS, LAGGED_TICKERS, 100)],
)
def test_scan_keeps_every_pair_the_prices_and_the_settings(
    fake_market, no_sp500_download, tmp_path, mode, columns, tickers, tested
):
    out = tmp_path / "pairs.csv"

    assert cli.main(["--mode", mode, "--tickers", tickers, "--top", "2", "--out", str(out)]) == 0

    everything = pd.read_csv(out.with_suffix(".all.csv"))
    assert list(everything.columns) == [c for c in columns if c != "rank"] + ["qualifying"]
    assert len(everything) == 10  # every pair of the 5 tickers was tested
    assert everything["qualifying"].dtype == bool
    kept = everything[everything["qualifying"]].drop(columns="qualifying")
    top = pd.read_csv(out).drop(columns="rank")  # the top rows are the first qualifying pairs
    assert kept.head(2).reset_index(drop=True).equals(top)

    closes = pd.read_csv(out.with_suffix(".closes.csv"), index_col=0)
    assert set(closes.columns) == set(tickers.split(","))
    assert len(closes) == 401  # every close the fake market served

    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["mode"] == mode
    assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", meta["generated_at"])
    assert meta["settings"]["top"] == 2
    assert meta["settings"]["lookback"] == 126
    assert meta["settings"]["min_abs_corr"] == (0.3 if mode == "lagged" else 0.0)
    assert meta["windows"]["ranking"]["returns"] == 126
    assert meta["windows"]["prior"]["returns"] == 126
    assert re.match(r"\d{4}-\d{2}-\d{2}$", meta["windows"]["ranking"]["start"])
    assert meta["tested"]["count"] == tested
    assert meta["tested"]["retained_tickers"] == 5
    assert meta["qualifying"] == int(everything["qualifying"].sum())
    assert meta["shown"] == len(top)
    assert meta["significant"] == int(everything[everything["qualifying"]]["significant_sidak"].sum())
    assert meta["prices"]["last_bar_forming"] is False  # the fake market ends after today
    assert meta["prices"]["missing_days"] == []
    assert meta["files"] == {"top": "pairs.csv", "all": "pairs.all.csv", "closes": "pairs.closes.csv"}


def test_sidecar_files_sit_next_to_a_custom_out_path(fake_market, no_sp500_download, tmp_path):
    out = tmp_path / "results" / "deep" / "mine.csv"

    assert cli.main(["--tickers", "SPY,SH,AAPL", "--out", str(out)]) == 0

    assert sorted(p.name for p in out.parent.iterdir()) == [
        "mine.all.csv", "mine.closes.csv", "mine.csv", "mine.meta.json",
    ]
    assert list(pd.read_csv(out).columns) == analytics.REPORT_COLUMNS  # the top rows file is as before


def test_a_scan_without_qualifying_pairs_still_keeps_every_pair(monkeypatch, tmp_path):
    same_everywhere = gbm_returns(1, 400)

    def fake_download(tickers, start, end, **kwargs):
        closes = make_closes({t: same_everywhere for t in tickers}, start="2025-01-02")
        return _yf_shaped(closes, list(tickers)), []

    monkeypatch.setattr(provider, "_download", fake_download)
    out = tmp_path / OUT

    assert cli.main(["--tickers", "AAPL,MSFT,XOM", "--out", str(out)]) == 0

    everything = pd.read_csv(out.with_suffix(".all.csv"))
    assert len(everything) == 3 and not everything["qualifying"].any()  # perfect pairs, none inverse
    assert pd.read_csv(out).empty
    assert json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))["qualifying"] == 0
