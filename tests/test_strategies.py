from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_backtest
from helpers import gbm_returns, make_closes
from inverted_finder import backtest, backtest_report, config, formation, history, strategies, universe

START = "2024-01-02"
REFERENCES = ("SPY", "BIL")
PLANTED = {("LEAD", "FOLL"), ("NLEAD", "NFOLL"), ("L2", "F2"), ("L3", "F3"), ("L4", "F4")}
TICKERS = [f"T{k}" for k in range(12)]


def _market(length: int = 900, noise: int = 11, planted: bool = True) -> dict:
    """Five planted leader-to-follower pairs, one of them inverse (the
    follower moves against the leader's earlier return), and `noise` stocks
    with no link, plus SPY and BIL. Independent apart from the planted links."""
    series = {}
    if planted:
        for k, (leader, follower, lag, share) in enumerate(
            [
                ("LEAD", "FOLL", 3, 0.95),
                ("L2", "F2", 1, 0.85),
                ("L3", "F3", 2, 0.75),
                ("L4", "F4", 5, 0.65),
                ("NLEAD", "NFOLL", 2, -0.9),
            ]
        ):
            lead = gbm_returns(100 + k, length, vol=0.01)
            follow = gbm_returns(200 + k, length, vol=0.004)
            follow[lag:] += share * lead[:-lag]
            series[leader], series[follower] = lead, follow
    for k in range(noise):
        series[f"N{k}"] = gbm_returns(300 + k, length, vol=0.01)
    series["SPY"] = gbm_returns(900, length, vol=0.008)
    series["BIL"] = np.full(length, 0.0001)
    return series


def _source(series, start: str = START) -> history.History:
    """A frozen history of `series`, every stock a member since 2000."""
    closes = make_closes(series, start=start)
    opening = closes * (1.0 + gbm_returns(777, closes.size, vol=0.002).reshape(closes.shape))
    members = pd.DataFrame(
        {
            "security": "",
            "sector": "Test",
            "joined": pd.Series(
                {t: pd.Timestamp("2000-01-01") for t in closes.columns if t not in REFERENCES},
                dtype="datetime64[ns]",
            ),
        }
    )
    members.index.name = "ticker"
    return history.History(open=opening, close=closes, members=members, frozen_on="test", path=Path("none"))


def _every_month(series) -> strategies.Library:
    return strategies.library(_source(series), first=None, last=None)


def _unhedged(plans, chosen, size: int) -> pd.DataFrame:
    """Every book of `chosen` with these plans, unhedged and at no cost."""
    return backtest.simulate(list(zip(chosen.books, chosen.months, plans)), "none", size, cost_bps=0.0)


def test_a_follower_is_traded_on_the_leader_s_return_lag_sessions_earlier():
    # The leader's close-to-close returns: the last five formation sessions d_-4..d_0, then the month d_1..d_4.
    # On d_1 the close-to-close return (0.001 then 0.9985 compounded: 1.0005) clears the threshold while
    # the session's own return (0.9985) does not.
    leader = [0.5, -0.5, 0.0, 2.0, -2.0, 1.0004985, -1.5, 0.5, 3.0]
    leader_night, leader_day = [0.001, 0.0, 0.0, 0.0], [0.9985, -1.5, 0.5, 3.0]
    # the follower tracks it from two sessions earlier: d_1..d_4 answer the leader's d_-1, d_0, d_1, d_2
    follower = [0.0] * 5 + [0.8 * value for value in (2.0, -2.0, 1.0004985, -1.5)]
    formed = pd.Timestamp("2025-06-30")
    window = pd.DataFrame(0.0, index=pd.bdate_range(end=formed, periods=126), columns=["A", "B"])
    window.iloc[-5:] = np.array([leader[:5], follower[:5]]).T
    traded = pd.bdate_range("2025-07-01", periods=4)
    zeros = backtest.Hedge(np.zeros(4), np.zeros(4), np.zeros(4))
    month = backtest.Month(
        days=traded,
        overnight=np.array([leader_night, [0.0] * 4]).T,
        intraday=np.array([leader_day, follower[5:]]).T,
        spy=zeros,
        universe=zeros,
        cash=np.zeros(4),
        nights=np.ones(4),
    )
    book = formation.Book(
        formed_on=formed,
        traded=traded,
        tickers=["A", "B"],
        returns=window,
        scan=None,
        vol=np.array([1.0, 1.0]),  # a leader return is already in units of its formation volatility
        beta=np.zeros(2),
        beta_universe=np.zeros(2),
    )

    def held(lag: int, correlation: float, threshold: float) -> strategies.Held:
        pairs = pd.DataFrame(
            {
                "rank": [1], "first": ["A"], "second": ["B"], "lag": [lag],
                "strength": [abs(correlation)], "correlation": [correlation], "rank_strength": [correlation],
            }
        )
        return strategies.delayed(book, month, pairs, threshold)

    # a position on d_1..d_4 follows the leader's return of d_-1, d_0, d_1, d_2: +2, -2, +1.0005, -1.5
    assert held(2, 0.8, 1.0).rows[:, 1].tolist() == [1.0, -1.0, 1.0, -1.0]
    assert held(2, -0.8, 1.0).rows[:, 1].tolist() == [-1.0, 1.0, -1.0, 1.0]  # the formation's sign turns the signal
    assert held(3, 0.8, 1.0).rows[:, 1].tolist() == [0.0, 1.0, -1.0, 1.0]  # one session further back: 0, +2, -2, +1.0005
    assert held(2, 0.8, 2.0).rows[:, 1].tolist() == [0.0, 0.0, 0.0, 0.0]  # nothing inside a stricter threshold
    assert held(2, 0.8, 1.0).rows[:, 0].tolist() == [0.0] * 4  # the leader itself is never traded
    pair = held(2, 0.8, 1.0).pairs
    assert list(pair.columns) == [*strategies.PAIR_COLUMNS, "realised"]
    assert pair["realised"].iloc[0] == pytest.approx(1.0)


def test_a_planted_lead_lag_pays_and_pays_nothing_when_the_signal_is_a_day_late():
    chosen = _every_month(_market())
    picks = chosen.picks("delayed", 5)
    assert {pair for pairs in picks for pair in zip(pairs["first"], pairs["second"])} == PLANTED

    result = strategies.run(chosen, "delayed", n=5, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",))
    on_time = backtest.measures(result.daily["none"])["excess_year"]

    late = []
    for book, month, pairs in zip(chosen.books, chosen.months, picks):
        rows = strategies.delayed(book, month, pairs, 1.0).rows
        late.append(backtest.one_day(np.vstack([np.zeros((1, rows.shape[1])), rows[:-1]]), "close"))
    a_day_late = backtest.measures(_unhedged(late, chosen, size=5))["excess_year"]

    assert on_time > 0.20
    assert abs(a_day_late) < on_time / 10


def test_an_inverse_planted_pair_is_traded_against_the_leader_and_counts_as_realised():
    chosen = _every_month(_market())

    result = strategies.run(chosen, "delayed", n=5, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",))

    inverse = result.pairs[result.pairs["second"] == "NFOLL"]
    assert len(inverse) == len(result.books) and (inverse["first"] == "NLEAD").all() and (inverse["lag"] == 2).all()
    assert (inverse["correlation"] < -0.7).all() and (inverse["realised"] > 0.6).all()  # the link held, against the leader
    # on their own, over every book, the follower's positions earn
    plans = []
    for book, month, pairs in zip(chosen.books, chosen.months, chosen.picks("delayed", 5)):
        rows = strategies.delayed(book, month, pairs, 1.0).rows
        alone = np.zeros_like(rows)
        alone[:, book.tickers.index("NFOLL")] = rows[:, book.tickers.index("NFOLL")]
        plans.append(backtest.one_day(alone, "close"))
    gross = _unhedged(plans, chosen, size=5)["gross"]
    assert gross.sum() > 0 and (gross.abs() > 0).mean() > 0.15


def test_on_prices_with_no_link_between_stocks_the_delayed_strategy_earns_nothing():
    chosen = _every_month(_market(length=1260, noise=101, planted=False))

    result = strategies.run(chosen, "delayed", n=50, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",))

    assert abs(backtest.measures(result.daily["none"])["excess_year"]) < 0.02


def test_every_selected_pair_is_listed_with_its_formation_strength_and_what_it_realised():
    result = strategies.run(
        _every_month(_market()), "delayed", n=5, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",)
    )

    lead = result.pairs[result.pairs["first"] == "LEAD"]
    assert len(lead) == len(result.books) and (lead["second"] == "FOLL").all() and (lead["lag"] == 3).all()
    assert (lead["strength"] > 0.8).all() and (lead["realised"] > 0.7).all()
    assert result.pairs_a_month().tolist() == [5] * len(result.books)
    assert not result.pairs.duplicated(["formed_on", "first"]).any()


def test_the_report_shows_every_figure_by_period_and_hedge():
    series = _market()
    series["BIL"] = np.linspace(0.00002, 0.0002, series["BIL"].size)  # a cash rate that drifts, as one does
    chosen = _every_month(series)
    result = strategies.run(chosen, "delayed", n=4, threshold=1.0, execution="close", cost_bps=10.0)

    text = backtest_report.format_result(result, chosen)

    for shown in (
        "Delayed pairs: at most 4 pairs a book, threshold 1 sigma, close execution, 10 bps a unit of change",
        "== whole period", "unhedged", "hedged with SPY", "hedged with the equal-weight universe",
        "SPY", "equal-weight universe", "cash (BIL)", "Pairs a month", "realised median", "Limits:",
    ):
        assert shown in text, shown
    assert "2010-2017" not in text  # a history too short for that period says nothing about it
    # SPY is measured over the run's own sessions, not over the whole history
    spy = backtest.measures(chosen.spy.reindex(result.daily["none"].index))
    spy_cells = next(line for line in text.splitlines() if line.startswith("SPY ")).split()
    assert spy_cells[1:5] == [f"{spy['excess_year']:+.1%}", f"{spy['total_year']:+.1%}", f"{spy['volatility']:.2f}", f"{spy['sharpe']:.2f}"]
    assert spy["days"] == len(result.daily["none"]) < len(chosen.spy)
    table = result.measures()
    assert list(table.index.get_level_values(0).unique()) == ["none", "spy", "universe"]
    assert list(table.index.get_level_values(1).unique()) == list(backtest.PERIODS)
    for hedge in ("none", "spy", "universe"):
        for column in (
            "excess_year", "total_year", "volatility", "sharpe", "sharpe_low", "sharpe_high", "t_stat",
            "drawdown", "turnover_year", "breakeven_bps", "overnight_year", "intraday_year", "net_exposure",
        ):
            assert np.isfinite(table.loc[hedge, "whole"][column]), (hedge, column)
    assert table.loc["none", "whole"]["turnover_year"] == pytest.approx(table.loc["spy", "whole"]["turnover_year"])
    whole_period = text.split("\n== ")[1]  # the whole period's section
    cells = next(line for line in whole_period.splitlines() if line.startswith("unhedged ")).split()
    figures = table.loc["none", "whole"]
    assert cells[9:14] == [
        f"{figures['turnover_year']:.1f}x", f"{figures['breakeven_bps']:+.1f}", f"{figures['overnight_year']:+.1%}",
        f"{figures['intraday_year']:+.1%}", f"{figures['net_exposure']:+.1%}",
    ]
    cash = chosen.spy["cash"].reindex(result.daily["none"].index).to_numpy()
    cash_cells = next(line for line in whole_period.splitlines() if line.startswith("cash (BIL) ")).split()
    every_day = chosen.spy["cash"].to_numpy()
    assert cash_cells[2] == "n/a" and cash_cells[3] == f"{np.prod(1.0 + cash) ** (backtest.TRADING_DAYS / len(cash)) - 1.0:+.1%}"
    assert cash_cells[3] != f"{np.prod(1.0 + every_day) ** (backtest.TRADING_DAYS / len(every_day)) - 1.0:+.1%}"  # the run's sessions, not the history's


def test_every_period_of_a_long_run_gets_its_own_figures():
    chosen = _every_month(_market())
    result = strategies.run(chosen, "delayed", n=4, threshold=1.0, execution="close", cost_bps=10.0)

    # the same run, read as if it had happened from 2016 to 2019, so that three more periods have sessions
    fake = pd.bdate_range("2015-12-31", periods=len(chosen.spy))
    place = {day: i for i, day in enumerate(chosen.spy.index)}

    def relabel(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.set_axis(fake[[place[day] for day in frame.index]])

    moved = chosen.spy.set_axis(fake)
    spread = strategies.Library(chosen.source, chosen.books, chosen.months, moved, relabel(chosen.equal_weight), chosen.ranked)
    long_run = strategies.Result(
        result.strategy, result.setting, result.pairs, result.books,
        {hedge: relabel(daily) for hedge, daily in result.daily.items()}, moved,
    )

    text = backtest_report.format_result(long_run, spread)

    headings = [line.strip("= ") for line in text.splitlines() if line.startswith("== ")]
    assert [heading.split(":")[0] for heading in headings] == ["whole period", "2010-2017", "2018-2026", "2019-2026"]
    measured = long_run.measures()
    run_days = relabel(result.daily["none"]).index
    spy = {period: backtest.measures(cut) for period, cut in backtest.by_period(relabel(chosen.spy).reindex(run_days)).items()}
    whole = measured.loc["none", "whole"]["sharpe"]
    for period in ("2010-2017", "2018-2026", "2019-2026"):
        section = text.split(f"== {backtest_report.PERIOD_TITLE[period]}:")[1].split("\n== ")[0]
        book = next(line for line in section.splitlines() if line.startswith("unhedged "))
        reference = next(line for line in section.splitlines() if line.startswith("SPY "))
        assert book.split()[4] == f"{measured.loc['none', period]['sharpe']:.2f}" != f"{whole:.2f}", period
        assert reference.split()[4] == f"{spy[period]['sharpe']:.2f}" != f"{spy['whole']['sharpe']:.2f}", period


def test_a_run_is_written_to_three_files(tmp_path):
    result = strategies.run(_every_month(_market()), "delayed", n=4, threshold=1.0, execution="close", cost_bps=10.0)

    paths = backtest_report.write(result, tmp_path / "backtest_delayed")

    assert [path.name for path in paths] == [
        "backtest_delayed_measures.csv", "backtest_delayed_months.csv", "backtest_delayed_pairs.csv"
    ]
    months = pd.read_csv(paths[1])
    assert len(months) == 3 * len(result.books) and set(months["hedge"]) == {"none", "spy", "universe"}
    assert months["pairs"].sum() == 3 * len(result.pairs)
    listed = pd.read_csv(paths[2])
    assert {"formed_on", "rank", "first", "second", "lag", "strength", "realised"} <= set(listed.columns)
    assert len(listed) == len(result.pairs)
    measured = pd.read_csv(paths[0])
    assert list(measured["period"].unique()) == list(backtest.PERIODS) and len(measured) == 3 * len(backtest.PERIODS)


def test_a_run_is_refused_for_a_setting_that_cannot_be_run(capsys):
    for argv, message in (
        (["--top", "0"], "--top must be at least 1"),
        (["--threshold", "-1"], "--threshold cannot be negative"),
        (["--start", "yesterday"], "--start must be a month, YYYY-MM, not 'yesterday'"),
        (["--start", "2026-05", "--end", "2025-01"], "--start is after --end"),
        (["--strategy", "all", "--out", "x"], "--out needs one --strategy"),
    ):
        assert run_backtest.main(argv) == 2
        assert message in capsys.readouterr().err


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


def test_run_backtest_reports_the_delayed_strategy_and_reruns_to_the_same_numbers(frozen, capsys, tmp_path):
    out = tmp_path / "result"

    assert run_backtest.main(["--strategy", "delayed", "--out", str(out)]) == 0
    first = capsys.readouterr().out
    files = sorted(tmp_path.glob("result_*.csv"))
    assert [path.name for path in files] == ["result_measures.csv", "result_months.csv", "result_pairs.csv"]
    before = [path.read_bytes() for path in files]

    assert "Delayed pairs: at most 25 pairs a book, threshold 1 sigma, open execution, 10 bps" in first
    assert "== whole period:" in first and "Pairs a month:" in first and "Limits:" in first
    assert "2010-2017" not in first  # the synthetic history runs from 2024
    assert run_backtest.main(["--strategy", "delayed", "--out", str(out)]) == 0
    assert capsys.readouterr().out == first
    assert [path.read_bytes() for path in files] == before


def test_run_backtest_without_a_strategy_runs_what_is_built_and_names_the_rest(frozen, capsys):
    assert run_backtest.main([]) == 0

    out = capsys.readouterr().out
    assert "Only the delayed-pair strategy is built so far (--strategy delayed)." in out and "Delayed pairs:" in out
    assert sorted(path.name for path in frozen.glob("backtest_*.csv")) == [
        "backtest_delayed_measures.csv", "backtest_delayed_months.csv", "backtest_delayed_pairs.csv"
    ]
    manifest = history.latest_history(frozen)
    assert history.load_history(manifest).close.shape == (480, len(TICKERS) + 2)
