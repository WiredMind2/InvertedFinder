import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_backtest
from helpers import gbm_returns, make_closes
from inverted_finder import backtest, backtest_report, formation, history, runner, strategies

START = "2024-01-02"
REFERENCES = ("SPY", "BIL")
PLANTED = {("LEAD", "FOLL"), ("NLEAD", "NFOLL"), ("L2", "F2"), ("L3", "F3"), ("L4", "F4")}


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


def _every_month(series) -> runner.Library:
    return runner.library(_source(series), first=None, last=None)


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
    def held(lag: int, correlation: float, threshold: float, leader_vol: float = 1.0) -> strategies.Held:
        book = formation.Book(
            formed_on=formed,
            traded=traded,
            tickers=["A", "B"],
            returns=window,
            scan=None,
            vol=np.array([leader_vol, 1.0]),  # at 1 a leader return is already in units of its formation volatility
            beta=np.zeros(2),
            beta_universe=np.zeros(2),
        )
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
    assert held(2, 0.8, 1.0, leader_vol=2.0).rows[:, 1].tolist() == [0.0] * 4  # a leader that moves twice as much: none clears 1
    assert held(2, 0.8, 1.0).rows[:, 0].tolist() == [0.0] * 4  # the leader itself is never traded
    pair = held(2, 0.8, 1.0).pairs
    assert list(pair.columns) == [*strategies.PAIR_COLUMNS, *strategies.EXTRAS["delayed"]]
    assert pair["realised"].iloc[0] == pytest.approx(1.0)
    assert held(2, -0.8, 1.0).pairs["realised"].iloc[0] == pytest.approx(-1.0)  # counted in the direction the formation found


def test_a_planted_lead_lag_pays_and_pays_nothing_when_the_signal_is_a_day_late():
    chosen = _every_month(_market())
    picks = chosen.picks("delayed", 5)
    assert {pair for pairs in picks for pair in zip(pairs["first"], pairs["second"])} == PLANTED

    result = runner.run(chosen, "delayed", n=5, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",))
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

    result = runner.run(chosen, "delayed", n=5, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",))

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

    result = runner.run(chosen, "delayed", n=50, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",))

    assert abs(backtest.measures(result.daily["none"])["excess_year"]) < 0.02


def test_every_selected_pair_is_listed_with_its_formation_strength_and_what_it_realised():
    result = runner.run(
        _every_month(_market()), "delayed", n=5, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",)
    )

    lead = result.pairs[result.pairs["first"] == "LEAD"]
    assert len(lead) == len(result.books) and (lead["second"] == "FOLL").all() and (lead["lag"] == 3).all()
    assert (lead["strength"] > 0.8).all() and (lead["realised"] > 0.7).all()
    assert result.pairs_a_month().tolist() == [5] * len(result.books)
    assert not result.pairs.duplicated(["formed_on", "first"]).any()


def test_the_report_shows_every_figure_by_period_and_hedge():
    series = _market(length=330, noise=3)
    series["BIL"] = np.linspace(0.00002, 0.0002, series["BIL"].size)  # a cash rate that drifts, as one does
    chosen = _every_month(series)
    result = runner.run(chosen, "delayed", n=4, threshold=1.0, execution="close", cost_bps=10.0)

    text = backtest_report.format_result(result, chosen)

    for shown in (
        "Delayed pairs: at most 4 pairs a book, threshold 1 sigma, close execution, 10 bps a unit of change",
        "== whole period", "unhedged", "hedged with SPY", "hedged with the equal-weight universe",
        "SPY", "equal-weight universe", "cash (BIL)", "Pairs a month", "realised median", "Limits:",
        "strongest quarter by rank",
    ):
        assert shown in text, shown
    assert "stayed inverse" not in text and text.count("above cash, in all, night, day:") == 1  # its own summary; the legend once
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
    result = runner.run(chosen, "delayed", n=4, threshold=1.0, execution="close", cost_bps=10.0)

    # the same run, read as if it had happened from 2016 to 2019, so that three more periods have sessions
    fake = pd.bdate_range("2015-12-31", periods=len(chosen.spy))
    place = {day: i for i, day in enumerate(chosen.spy.index)}

    def relabel(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.set_axis(fake[[place[day] for day in frame.index]])

    moved = chosen.spy.set_axis(fake)
    spread = runner.Library(chosen.source, chosen.books, chosen.months, moved, relabel(chosen.equal_weight), chosen.ranked)
    long_run = runner.Result(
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


def test_a_run_is_written_to_three_files():
    result = runner.run(_every_month(_market(length=330, noise=3)), "delayed", n=4, threshold=1.0, execution="close", cost_bps=10.0)

    with tempfile.TemporaryDirectory() as folder:
        paths = backtest_report.write(result, Path(folder) / "backtest_delayed")
        months = pd.read_csv(paths[1])
        listed = pd.read_csv(paths[2])
        measured = pd.read_csv(paths[0])

    assert [path.name for path in paths] == [
        "backtest_delayed_measures.csv", "backtest_delayed_months.csv", "backtest_delayed_pairs.csv"
    ]
    assert len(months) == 3 * len(result.books) and set(months["hedge"]) == {"none", "spy", "universe"}
    assert months["pairs"].sum() == 3 * len(result.pairs)
    assert {"formed_on", "rank", "first", "second", "lag", "strength", "realised"} <= set(listed.columns)
    assert len(listed) == len(result.pairs) and (listed["strategy"] == "delayed").all()
    assert list(measured["period"].unique()) == list(backtest.PERIODS) and len(measured) == 3 * len(backtest.PERIODS)
    assert (measured["strategy"] == "delayed").all() and (measured["n"] == 4).all() and measured["rule"].isna().all()


def test_the_equal_weight_universe_is_shown_above_cash_as_spy_is():
    chosen = _every_month(_market(length=330, noise=3))
    frame = chosen.equal_weight

    closes = chosen.source.close  # built again from the closes: each month's eligible stocks at equal weight, close to close
    raw = np.concatenate([closes[book.tickers].pct_change().loc[book.traded].mean(axis=1).to_numpy() for book in chosen.books])
    cash = chosen.spy["cash"].reindex(frame.index).to_numpy()

    np.testing.assert_allclose(frame["total"], raw, atol=1e-12)
    np.testing.assert_allclose(frame["excess"], raw - cash, atol=1e-12)  # above cash, as SPY's frame is
    np.testing.assert_allclose(frame["cash"], cash)
    spy = chosen.spy.reindex(frame.index)
    np.testing.assert_allclose(spy["excess"], spy["total"] - spy["cash"])


def test_a_run_is_refused_for_a_setting_that_cannot_be_run(capsys):
    for argv, message in (
        (["--top", "0"], "--top must be at least 1"),
        (["--threshold", "-1"], "--threshold cannot be negative"),
        (["--start", "yesterday"], "--start must be a month, YYYY-MM, not 'yesterday'"),
        (["--start", "2026-05", "--end", "2025-01"], "--start is after --end"),
        (["--strategy", "all", "--out", "x"], "--out needs one --strategy"),
        (["--strategy", "delayed", "--rule", "reversal"], "--rule is for --strategy inverse"),
        (["--baselines", "0"], "--baselines must be at least 1"),
        (["--workers", "0"], "--workers must be at least 1"),
        (["--baselines", "5", "--top", "50"], "--baselines judges the protocol's headline, 25 pairs, the open execution"),
        (["--baselines", "5", "--execution", "close"], "--baselines judges the protocol's headline"),
        (["--baselines", "5", "--threshold", "1"], "--baselines judges the protocol's headline"),  # 2 is the pairs rule's own
        (["--strategy", "inverse", "--baselines", "5", "--rule", "reversal"], "--baselines judges the inverse strategy's headline rule"),
        (["--baselines", "5", "--start", "2015-01"], "--baselines judges the protocol's verdict over its whole period"),
        (["--strategy", "pairs", "--baselines", "5", "--end", "2020-12"], "--baselines judges the protocol's verdict over its whole period"),
    ):
        assert run_backtest.main(argv) == 2
        assert message in capsys.readouterr().err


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


def test_run_backtest_without_a_strategy_runs_every_strategy(frozen, capsys):
    assert run_backtest.main([]) == 0

    out = capsys.readouterr().out
    assert "Delayed pairs: at most 25 pairs a book, threshold 1 sigma" in out
    assert (
        "The pairs rule: at most 25 pairs a book, entries beyond 2 formation standard deviations of the spread, "
        "pairs above a 0.9 correlation left out, open execution, 10 bps a unit of change" in out
    )
    for rule in ("autocorrelation", "reversal", "continuation"):
        assert f"Inverse pairs, {rule} rule: at most 25 pairs a book" in out
    assert sorted(path.name for path in frozen.glob("backtest_*.csv")) == [
        "backtest_delayed_measures.csv", "backtest_delayed_months.csv", "backtest_delayed_pairs.csv",
        "backtest_inverse_measures.csv", "backtest_inverse_months.csv", "backtest_inverse_pairs.csv",
        "backtest_pairs_measures.csv", "backtest_pairs_months.csv", "backtest_pairs_pairs.csv",
    ]
    assert history.load_history(history.latest_history(frozen)).close.shape == (480, 14)  # twelve stocks, SPY and BIL


def test_run_backtest_reports_the_inverse_rules_and_reruns_to_the_same_numbers(frozen, capsys, tmp_path):
    out = tmp_path / "inverse"

    assert run_backtest.main(["--strategy", "inverse", "--out", str(out)]) == 0
    first = capsys.readouterr().out
    files = sorted(tmp_path.glob("inverse_*.csv"))
    before = [path.read_bytes() for path in files]

    assert first.count("== whole period:") == 3 and first.count("Reported without a verdict") == 2
    assert "the autocorrelation rule is the headline of the inverse strategy" in first
    assert run_backtest.main(["--strategy", "inverse", "--out", str(out)]) == 0
    assert capsys.readouterr().out == first and [path.read_bytes() for path in files] == before

    assert run_backtest.main(["--strategy", "inverse", "--rule", "continuation", "--out", str(out)]) == 0

    one = capsys.readouterr().out
    assert one.count("== whole period:") == 1 and "Inverse pairs, continuation rule:" in one
    assert "autocorrelation rule:" not in one.split("Reported without a verdict")[0]


def test_run_backtest_reports_the_pairs_rule_and_reruns_to_the_same_numbers(frozen, capsys, tmp_path):
    out = tmp_path / "pairs"

    assert run_backtest.main(["--strategy", "pairs", "--out", str(out)]) == 0
    first = capsys.readouterr().out
    files = sorted(tmp_path.glob("pairs_*.csv"))
    before = [path.read_bytes() for path in files]

    assert first.count("== whole period:") == 1 and "Reported without a verdict" not in first
    assert (
        "The pairs rule: at most 25 pairs a book, entries beyond 2 formation standard deviations of the spread, "
        "pairs above a 0.9 correlation left out, open execution, 10 bps a unit of change" in first
    )
    assert "What the rule did:" in first
    assert pd.read_csv(out.parent / "pairs_months.csv")["cost"].sum() > 0.0  # it did trade
    assert run_backtest.main(["--strategy", "pairs", "--out", str(out)]) == 0
    assert capsys.readouterr().out == first and [path.read_bytes() for path in files] == before

    assert run_backtest.main(["--strategy", "pairs", "--threshold", "1", "--out", str(out)]) == 0
    assert "entries beyond 1 formation standard deviations of the spread" in capsys.readouterr().out


def _inverse_market(persistence: float, length: int = 900, noise: int = 11) -> dict:
    """A pair that moves against each other (REV1 plus half of a relative
    return, REV2 minus half, each with a little of its own) whose relative
    return carries over from one session to the next by `persistence`
    (negative: it reverses), and `noise` stocks with no link, plus SPY and BIL."""
    shock = gbm_returns(700, length, vol=0.01)
    relative = np.zeros(length)
    for t in range(1, length):
        relative[t] = persistence * relative[t - 1] + shock[t]
    series = {
        "REV1": 0.5 * relative + gbm_returns(601, length, vol=0.003),
        "REV2": -0.5 * relative + gbm_returns(602, length, vol=0.003),
    }
    for k in range(noise):
        series[f"N{k}"] = gbm_returns(300 + k, length, vol=0.01)
    series["SPY"] = gbm_returns(900, length, vol=0.008)
    series["BIL"] = np.full(length, 0.0001)
    return series


def _inverse_held(window: np.ndarray, month: np.ndarray, vol, rule: str, threshold: float = 1.0) -> strategies.Held:
    """What strategy 2 holds in a book built by hand: `window` and `month`
    are (sessions, 2) returns of stocks A and B over the formation window
    and the four traded sessions; the pair's formation correlation is -0.5."""
    formed, traded = pd.Timestamp("2025-06-30"), pd.bdate_range("2025-07-01", periods=4)
    zeros = backtest.Hedge(np.zeros(4), np.zeros(4), np.zeros(4))
    book = formation.Book(
        formed_on=formed,
        traded=traded,
        tickers=["A", "B"],
        returns=pd.DataFrame(window, index=pd.bdate_range(end=formed, periods=len(window))),
        scan=None,
        vol=np.array(vol, dtype=float),
        beta=np.zeros(2),
        beta_universe=np.zeros(2),
    )
    sessions = backtest.Month(
        days=traded, overnight=np.zeros((4, 2)), intraday=month, spy=zeros, universe=zeros, cash=np.zeros(4), nights=np.ones(4)
    )
    pairs = pd.DataFrame(
        {"rank": [1], "first": ["A"], "second": ["B"], "lag": [0], "strength": [0.5],
         "correlation": [-0.5], "rank_strength": [-0.5]}
    )
    return strategies.inverse(book, sessions, pairs, threshold, rule)


def test_an_inverse_pair_is_traded_on_the_relative_return_of_the_session_just_closed():
    # g, the first stock's return less the second's. The last formation session and the month d_1..d_4
    # hold +2, -2, +0.5, +3, +2.5: a decision at the close of d_t reads the g of d_t, so the four
    # decisions see +2, -2, +0.5, +3.
    alternating = np.where(np.arange(126) % 2, 1.0, -1.0)  # a relative move that reverses every session
    alternating[-1] = 2.0
    drifting = 1.0 + 0.5 * np.sin(np.arange(126) / 12.0)  # one that carries over
    drifting += 2.0 - drifting[-1]
    month_g = np.array([-2.0, 0.5, 3.0, 2.5])

    def held(window_g: np.ndarray, rule: str, threshold: float = 1.0) -> strategies.Held:
        def halves(g: np.ndarray) -> np.ndarray:  # A is plus half of g, B minus half
            return np.column_stack([g / 2, -g / 2])

        return _inverse_held(halves(window_g), halves(month_g), [1.0, 1.0], rule, threshold)

    reversal, continuation = [-1.0, 1.0, 0.0, -1.0], [1.0, -1.0, 0.0, 1.0]
    for rule, expected in (("reversal", reversal), ("continuation", continuation)):
        got = held(alternating, rule)
        assert got.rows[:, 0].tolist() == expected and got.rows[:, 1].tolist() == [-value for value in expected]
    assert held(alternating, "reversal", threshold=0.0).rows[:, 0].tolist() == [-1.0, 1.0, -1.0, -1.0]  # a g of +0.5 trades, as a short
    at_the_line = np.full(126, 0.5)
    at_the_line[-1] = 1.0
    assert held(at_the_line, "reversal").rows[:, 0].tolist() == [0.0, 1.0, 0.0, -1.0]  # a g of exactly 1 does not trade
    with pytest.raises(ValueError, match="unknown rule"):
        held(alternating, "momentum")

    # the autocorrelation rule follows the formation window: reversal where g reversed there, continuation where it carried over
    undoes, carries = held(alternating, "autocorrelation"), held(drifting, "autocorrelation")
    assert undoes.rows[:, 0].tolist() == reversal and carries.rows[:, 0].tolist() == continuation
    assert undoes.pairs["autocorrelation"].iloc[0] < -0.9 and carries.pairs["autocorrelation"].iloc[0] > 0.9
    assert undoes.pairs["direction"].iloc[0] == "reversal" and carries.pairs["direction"].iloc[0] == "continuation"

    pair = undoes.pairs
    assert list(pair.columns) == [*strategies.PAIR_COLUMNS, *strategies.EXTRAS["inverse"]]
    assert pair["realised"].iloc[0] == pytest.approx(1.0)  # A is minus B all month: it stayed inverse, in the formation's direction
    through = np.concatenate([[2.0], month_g])  # g from the formation close: the month's pairs of sessions
    assert pair["realised_autocorrelation"].iloc[0] == pytest.approx(np.corrcoef(through[:-1], through[1:])[0, 1])


def test_each_leg_of_an_inverse_pair_is_measured_in_its_own_formation_volatility():
    # A moves twice as much as B over the window. A gains 1.5 where B gains 1.0: in each one's own
    # volatility 0.75 against 1.0, a relative move of -0.25, although A gained more.
    window = np.tile([1.5, 1.0], (126, 1))
    month = np.tile([1.5, 1.0], (4, 1))

    measured = _inverse_held(window, month, vol=[2.0, 1.0], rule="reversal", threshold=0.0)
    same_size = _inverse_held(window, month, vol=[1.0, 1.0], rule="reversal", threshold=0.0)

    assert measured.rows.tolist() == [[1.0, -1.0]] * 4  # A fell short: reversal is long A, short B
    assert same_size.rows.tolist() == [[-1.0, 1.0]] * 4  # read at the same size, A gained more


@pytest.mark.parametrize("persistence, pays", [(-0.8, "reversal"), (0.8, "continuation")])
def test_the_rule_that_matches_a_planted_relative_move_pays_and_the_other_one_loses(persistence, pays):
    chosen = _every_month(_inverse_market(persistence))
    assert {(pair.first, pair.second) for pairs in chosen.picks("inverse", 1) for pair in pairs.itertuples()} == {("REV1", "REV2")}

    results = runner.rules(chosen, n=1, threshold=0.0, execution="close", cost_bps=0.0, hedges=("none",))
    above = {rule: backtest.measures(result.daily["none"])["excess_year"] for rule, result in results.items()}

    loses = "continuation" if pays == "reversal" else "reversal"
    assert above[pays] > 0.10 and above[loses] < -0.10
    assert above["autocorrelation"] == pytest.approx(above[pays])  # the formation window says which way the move goes
    headline = results["autocorrelation"].pairs
    assert (headline["direction"] == pays).all() and (headline["correlation"] < -0.3).all()
    assert (headline["realised"] > 0.3).all()  # the pair stayed inverse the next month


def test_on_prices_with_no_link_between_stocks_no_direction_rule_earns_anything():
    chosen = _every_month(_market(length=1260, noise=101, planted=False))

    results = runner.rules(chosen, n=50, threshold=1.0, execution="close", cost_bps=0.0, hedges=("none",))

    above = {rule: backtest.measures(result.daily["none"])["excess_year"] for rule, result in results.items()}
    assert max(abs(value) for value in above.values()) < 0.02


def test_the_inverse_report_marks_its_headline_rule_and_prints_the_medians_by_year():
    chosen = _every_month(_inverse_market(-0.8, length=330, noise=11))
    results = runner.rules(chosen, n=1, threshold=1.0, execution="close", cost_bps=10.0)

    headline = backtest_report.format_result(results["autocorrelation"], chosen)
    other = backtest_report.format_result(results["continuation"], chosen)

    assert headline.startswith(
        "Inverse pairs, autocorrelation rule: at most 1 pairs a book, threshold 1 sigma, close execution, 10 bps"
    )
    assert "the autocorrelation rule is the headline of the inverse strategy" in headline
    assert "Reported without a verdict" not in headline
    assert other.startswith("Inverse pairs, continuation rule:") and "Reported without a verdict" in other
    for shown in (
        "== whole period", "unhedged", "hedged with SPY", "hedged with the equal-weight universe", "SPY",
        "Pairs a month", "Limits:", "stayed inverse", "under the autocorrelation rule", "by the year they were formed",
        "had a negative formation correlation",
    ):
        assert shown in headline, shown
    assert "under the autocorrelation rule" not in other and headline.count("above cash, in all, night, day:") == 1
    assert "strongest quarter by rank" not in headline  # that summary is the delayed strategy's
    pairs = results["autocorrelation"].pairs
    block = headline.split("by the year they were formed:")[1]
    by_year = pairs.groupby(pairs["formed_on"].dt.year)["correlation"]
    for year, part in by_year:
        assert str(year) in block and f"{part.median():+.3f}" in block and f"{(part < 0).mean():.0%}" in block, year
    assert (
        f"{(pairs['correlation'] < 0).mean():.1%} of the {len(pairs)} selected pairs had a negative formation correlation"
        in headline
    )
    # the figures are the delayed strategy's, hedge by hedge and period by period
    figures = results["autocorrelation"].measures()
    unhedged = next(line for line in headline.splitlines() if line.startswith("unhedged "))
    assert unhedged.split()[1:5] == [
        f"{figures.loc['none', 'whole']['excess_year']:+.1%}", f"{figures.loc['none', 'whole']['total_year']:+.1%}",
        f"{figures.loc['none', 'whole']['volatility']:.2f}", f"{figures.loc['none', 'whole']['sharpe']:.2f}",
    ]


def test_the_inverse_report_says_how_many_of_its_pairs_were_indeed_inverse():
    # Four pairs over two years, two a book. One of those formed in 2010 is the least positive pair of its month,
    # a negative one being missing; both of those formed in 2011 are negative.
    pairs = pd.DataFrame(
        {
            "formed_on": pd.to_datetime(["2010-01-29", "2010-02-26", "2011-01-31", "2011-02-28"]),
            "correlation": [-0.31, 0.07, -0.42, -0.55],
            "realised": [0.2, -0.1, np.nan, 0.3],
            "autocorrelation": [-0.2, 0.1, 0.3, np.nan],
            "realised_autocorrelation": [0.1, 0.2, -0.1, 0.4],
            "direction": ["reversal", "continuation", "continuation", "reversal"],
        }
    )
    result = SimpleNamespace(pairs=pairs, setting={"rule": "autocorrelation", "n": 2})

    lines = backtest_report._inverse_summary(result)

    text = "\n".join(lines)
    assert (
        "75.0% of the 4 selected pairs had a negative formation correlation. The others are the least positive pairs: "
        "in those months fewer than 2 negative pairs could be picked." in text
    )
    block = text.split("the median, then the share negative:")[1]
    assert [line.strip() for line in block.splitlines() if line.strip()] == [
        "  ".join(f"{year:>7d}" for year in (2010, 2011)).strip(),
        "  ".join(f"{median:>+7.3f}" for median in (-0.12, -0.485)).strip(),
        "  ".join(f"{share:>7.0%}" for share in (0.5, 1.0)).strip(),
    ]


def test_the_inverse_rules_stack_in_the_same_files():
    chosen = _every_month(_inverse_market(-0.8, length=330, noise=11))
    results = runner.rules(chosen, n=1, threshold=1.0, execution="close", cost_bps=10.0)

    with tempfile.TemporaryDirectory() as folder:
        paths = backtest_report.write(list(results.values()), Path(folder) / "backtest_inverse")
        measured, months, listed = (pd.read_csv(path) for path in paths)

    assert list(measured["rule"].unique()) == list(strategies.RULES) and (measured["strategy"] == "inverse").all()
    assert len(measured) == len(strategies.RULES) * len(backtest.HEDGES) * len(backtest.PERIODS)
    assert {"strategy", "rule", "direction", "autocorrelation", "realised", "realised_autocorrelation"} <= set(listed.columns)
    assert list(listed["rule"].unique()) == list(strategies.RULES) and len(listed) == 3 * len(results["reversal"].pairs)
    assert list(months["rule"].unique()) == list(strategies.RULES) and (months["strategy"] == "inverse").all()
