"""The assessment: the sector factors, the return left after them, what a
book adds to a holding of the S&P 500, the verdict under the protocol, the
grid, and the command line that prints them."""

import re
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_backtest
from inverted_finder import assessment, backtest, backtest_report, baselines, history, runner, strategies
from test_pairs_rule import _swing_market
from test_strategies import _market, _source

DAYS = pd.bdate_range("2025-01-02", periods=4)
SPY = pd.DataFrame({"total": [0.01, -0.02, 0.03, 0.01], "cash": 0.0, "excess": [0.01, -0.02, 0.03, 0.01]}, index=DAYS)
BOOK = pd.Series([0.005, 0.004, -0.001, 0.002], index=DAYS)
LIMITS = {"random": 1.0, "sector": 0.5}


def test_sector_factors_are_the_equal_weight_return_of_the_members_of_the_time():
    days = pd.bdate_range("2025-01-02", periods=5)
    close = pd.DataFrame(
        {
            "SPY": [100.0, 101.0, 102.01, 103.0301, 104.060401],
            "BIL": 100.0 * 1.0001 ** np.arange(5),  # cash earns a hundredth of a percent a session
            "A": [10.0, 11.0, 11.0, 11.0, 11.0],
            "B": [20.0, 20.0, 22.0, 22.0, 22.0],
            "C": [30.0, 30.0, 30.0, 33.0, 33.0],
            "D": [40.0, np.nan, 41.0, 44.0, 44.0],  # no close on the second session: two returns missing
            "E": [50.0, 50.0, 50.0, 55.0, 55.0],
        },
        index=days,
    )
    members = pd.DataFrame(
        {
            "security": "",
            "sector": {"A": "Tech", "B": "Tech", "C": "Energy", "D": "Tech", "E": None, "SPY": "", "BIL": ""},
            "joined": {
                "A": "2000-01-01", "B": "2000-01-01", "C": "2025-01-06", "D": "2000-01-01", "E": "2000-01-01",
                "SPY": "2000-01-01", "BIL": "2000-01-01",
            },
        }
    )
    members.index.name = "ticker"
    members["joined"] = pd.to_datetime(members["joined"])
    source = history.History(open=close, close=close, members=members, frozen_on="test", path=Path("none"))

    table = assessment.factors(source)

    assert list(table.columns) == ["SPY", "Energy", "Tech"] and len(table) == 4
    np.testing.assert_allclose(table["SPY"], [0.0099] * 4, atol=1e-8)
    # A gains on the second session and B on the third, D on the fourth after two sessions without a return: the
    # sector's return is the mean over the stocks that have one, less cash. E gains on the fourth too, but its
    # sector is not known, so it is in no mean: its 10% is not Tech's.
    np.testing.assert_allclose(
        table["Tech"], [0.05 - 0.0001, 0.05 - 0.0001, (44.0 / 41.0 - 1.0) / 3.0 - 0.0001, -0.0001], atol=1e-8
    )
    # C gains 10% on the fourth session, the day it joins: not as a member. From the next session it is Energy's alone.
    assert table["Energy"].iloc[:3].isna().all() and table["Energy"].iloc[3] == pytest.approx(-0.0001, abs=1e-8)


def test_the_factor_check_recovers_a_planted_alpha():
    rng = np.random.default_rng(7)
    count = 4000
    table = pd.DataFrame(
        rng.normal(0.0002, 0.01, (count, 2)), columns=["SPY", "Tech"], index=pd.bdate_range("2010-01-04", periods=count)
    )
    design = np.column_stack([np.ones(count), table.to_numpy()])
    loadings = np.array([0.0003, 0.5, -0.25])  # 7.6% a year over SPY and the sector
    shock = rng.normal(0.0, 0.004 * np.sqrt(0.75), count)
    noise = np.zeros(count)  # carrying half of the session before's over, as daily returns do
    for t in range(1, count):
        noise[t] = 0.5 * noise[t - 1] + shock[t]
    excess = pd.Series(design @ loadings + noise, index=table.index)

    found = assessment.factor_check(excess, table)

    assert found["alpha_year"] == pytest.approx(0.0003 * 252, abs=0.055)  # within two Newey-West standard errors of it
    residual = (design @ loadings + noise) - design @ np.linalg.lstsq(design, design @ loadings + noise, rcond=None)[0]
    plain_t = 0.0003 / (residual.std(ddof=3) / np.sqrt(count))  # as if the days were independent, which they are not
    assert 2.2 < found["alpha_t"] < 0.8 * plain_t
    without = pd.Series(design @ (loadings * np.array([0.0, 1.0, 1.0])) + noise, index=table.index)
    assert abs(assessment.factor_check(without, table)["alpha_year"]) < 0.055  # none planted: none found
    alone = assessment.factor_check(excess, table.iloc[:, :0])  # no factor: the intercept is the mean, its t the engine's
    assert alone["alpha_year"] == pytest.approx(excess.mean() * 252)
    assert alone["alpha_t"] == pytest.approx(backtest.newey_west_t(excess), rel=1e-9)


def test_the_overlay_is_spy_plus_the_book_and_the_verdict_follows_the_protocol():
    added = assessment.overlay(BOOK, SPY)

    market = SPY["excess"]
    np.testing.assert_allclose(added["spy_sharpe"], market.mean() / market.std() * sqrt(252))
    assert added["spy_wealth"] == pytest.approx(1.01 * 0.98 * 1.03 * 1.01)
    assert added["wealth"] == pytest.approx(1.015 * 0.984 * 1.029 * 1.012)
    assert added["first_half"] == pytest.approx(1.005 * 1.004 - 1.0)  # the book's excess over each half of the sessions
    assert added["second_half"] == pytest.approx(0.999 * 1.002 - 1.0)
    assert added["sharpe"] > added["spy_sharpe"] and added["wealth"] > added["spy_wealth"]

    strong = {"spy": 1.5, "universe": 1.2}
    assert assessment.verdict(strong, LIMITS, 0.76, added)["verdict"] == assessment.BEATS  # the guard, then SPY's Sharpe
    weaker = {"spy": 1.5, "universe": 0.6}  # judged on the lower hedge: above both bands, not above SPY
    narrow = {"random": 0.55, "sector": 0.5}
    found = assessment.verdict(weaker, narrow, 0.76, added)
    assert found == {"lower": 0.6, "guard": True, "verdict": assessment.IMPROVES}
    assert assessment.verdict(strong, {"random": 1.3, "sector": 0.5}, 0.76, added)["verdict"] == assessment.NOTHING
    assert assessment.verdict({"spy": 1.5, "universe": 0.4}, narrow, 0.76, added)["verdict"] == assessment.NOTHING
    assert assessment.verdict(weaker, {"random": 0.55, "sector": 0.65}, 0.76, added)["guard"] is False  # both bands
    losing = assessment.overlay(-BOOK, SPY)
    assert assessment.verdict(weaker, narrow, 0.76, losing)["verdict"] == assessment.NOTHING  # ahead in neither half
    assert assessment.verdict({"spy": 1.0, "universe": 1.0}, LIMITS, 0.76, added)["guard"] is False  # at a band, not above it
    for failing in (  # a better Sharpe, a better wealth, a positive excess return in both halves: each on its own
        {"spy_sharpe": 0.5, "sharpe": 0.6, "spy_wealth": 2.0, "wealth": 1.5, "first_half": 0.1, "second_half": 0.1},
        {"spy_sharpe": 0.5, "sharpe": 0.6, "spy_wealth": 2.0, "wealth": 2.5, "first_half": -0.1, "second_half": 0.1},
        {"spy_sharpe": 0.5, "sharpe": 0.6, "spy_wealth": 2.0, "wealth": 2.5, "first_half": 0.1, "second_half": -0.1},
        {"spy_sharpe": 0.6, "sharpe": 0.5, "spy_wealth": 2.0, "wealth": 2.5, "first_half": 0.1, "second_half": 0.1},
    ):
        assert assessment.verdict(weaker, narrow, 0.76, failing)["verdict"] == assessment.NOTHING
    missing = assessment.verdict({"spy": 1.5, "universe": float("nan")}, narrow, 0.76, added)  # whichever hedge lacks one
    assert np.isnan(missing["lower"]) and missing["guard"] is False and missing["verdict"] == assessment.NOTHING


def test_the_grid_is_the_protocol_s_settings_with_the_headline_first_and_no_verdict():
    for name in strategies.STRATEGIES:
        grid = runner.settings(name)

        assert len(grid) == 24 and len({tuple(sorted(setting.items())) for setting in grid}) == 24
        assert grid[0] == runner.headline(name) == {
            "n": 25, "threshold": strategies.ENTRY[name], "execution": "open", "cost_bps": 10.0
        }
        assert {setting["n"] for setting in grid} == {10, 25, 50}
        assert {setting["threshold"] for setting in grid} == ({1.0, 2.0} if name == "pairs" else {0.0, 1.0})
        assert {setting["execution"] for setting in grid} == {"close", "open"}
        assert {setting["cost_bps"] for setting in grid} == {0.0, 10.0}

    chosen = runner.library(_source(_market(length=600)), first=None, last=None)

    table = runner.grid(chosen, ["delayed"])

    assert len(table) == 24 * len(backtest.HEDGES) and "verdict" not in table.columns
    assert table["headline"].sum() == len(backtest.HEDGES) and table.iloc[: len(backtest.HEDGES)]["headline"].all()
    headline = runner.run(chosen, "delayed", **runner.headline("delayed"))
    for hedge, row in table.iloc[: len(backtest.HEDGES)].set_index("hedge").iterrows():
        assert row["strategy"] == "delayed" and row["days"] == len(headline.daily[hedge])
        assert row["sharpe"] == pytest.approx(backtest.measures(headline.daily[hedge])["sharpe"])


def test_a_book_is_judged_on_its_lower_sharpe_against_both_bands():
    chosen = runner.library(_source(_swing_market(length=600, noise=11)), first=None, last=None)
    results = {name: runner.run(chosen, name, **runner.headline(name)) for name in ("delayed", "pairs")}
    table = assessment.factors(chosen.source)

    verdicts, bands = assessment.assess(chosen, results, draws=6, workers=1)

    assert len(bands) == 2 * 2 * 6 and bands.groupby(["strategy", "band"]).size().tolist() == [6] * 4
    assert verdicts["strategy"].tolist() == ["delayed", "pairs"]
    first, last = (f"{book.formed_on:%Y-%m}" for book in (chosen.books[0], chosen.books[-1]))
    explicit = baselines.run_draws(chosen.source, "pairs", "random", range(6), first=first, last=last)  # at the headline's setting
    columns = ["draw", "pairs", "left_out", "spy", "universe", "spy_turnover", "universe_turnover"]
    pd.testing.assert_frame_equal(
        bands.query("strategy == 'pairs' and band == 'random'").drop(columns=["strategy", "band"]).reset_index(drop=True)[columns],
        explicit[columns],
    )
    for row in verdicts.itertuples(index=False):
        result = results[row.strategy]
        mine = bands[bands["strategy"] == row.strategy]
        limits = {band: baselines.band_limit(baselines.statistic(mine[mine["band"] == band])) for band in baselines.BANDS}
        assert (row.random_limit, row.sector_limit) == (limits["random"], limits["sector"])
        assert row.random_without_sharpe == 0 and row.sector_without_sharpe == 0
        assert row.random_turnover == pytest.approx(mine.query("band == 'random'")["spy_turnover"].median())
        assert (row.traded_from, row.traded_to) == (
            f"{chosen.books[0].traded[0]:%Y-%m-%d}", f"{chosen.books[-1].traded[-1]:%Y-%m-%d}",
        )
        assert row.lower == min(row.sharpe_spy, row.sharpe_universe)
        assert row.lower == pytest.approx(assessment.sharpes(result.daily)[row.lower_hedge])
        assert row.guard == (row.lower > row.random_limit and row.lower > row.sector_limit)
        run_days = result.daily["spy"].index
        assert row.spy_sharpe == pytest.approx(backtest.measures(result.spy.reindex(run_days))["sharpe"])
        added = assessment.overlay(result.daily[row.lower_hedge]["excess"], result.spy)
        assert (row.with_book_sharpe, row.spy_wealth, row.with_book_wealth, row.first_half, row.second_half) == pytest.approx(
            (added["sharpe"], added["spy_wealth"], added["wealth"], added["first_half"], added["second_half"])
        )
        checked = assessment.factor_check(result.daily["spy"]["excess"], table)
        assert (row.alpha_spy, row.alpha_t_spy) == pytest.approx((checked["alpha_year"], checked["alpha_t"]))
    pairs, delayed = verdicts.iloc[1], verdicts.iloc[0]
    assert pairs["guard"] and pairs["verdict"] == assessment.BEATS  # the planted mean-reverting spread clears both bands
    assert not delayed["guard"] and delayed["verdict"] == assessment.NOTHING
    both = bands[bands["strategy"] == "pairs"].copy()
    both.loc[both.index[0], "spy"] = np.nan  # one random book without a Sharpe under the SPY hedge
    short = assessment.judge(chosen, results["pairs"], both, table)
    assert short["random_without_sharpe"] == 1 and short["sector_without_sharpe"] == 0
    assert short["random_limit"] == pytest.approx(baselines.band_limit(baselines.statistic(both[both["band"] == "random"])))


def test_no_verdict_for_a_book_that_is_not_at_the_headline_setting():
    chosen = runner.library(_source(_market(length=330, noise=3)), first=None, last=None)
    table = assessment.factors(chosen.source)
    no_band = pd.DataFrame(
        {name: pd.Series(dtype=float) for name in ("pairs", "left_out", "spy", "universe", "spy_turnover", "universe_turnover")}
    ).assign(band=pd.Series(dtype=str))
    at_the_headline = {"execution": "open", "cost_bps": 10.0}

    for result in (
        runner.run(chosen, "delayed", n=10, threshold=1.0, **at_the_headline),
        runner.run(chosen, "delayed", n=25, threshold=0.0, **at_the_headline),
        runner.run(chosen, "inverse", n=25, threshold=1.0, rule="reversal", **at_the_headline),
    ):
        with pytest.raises(ValueError, match="the protocol's verdict is for the headline setting"):
            assessment.judge(chosen, result, no_band, table)
    assert assessment.judge(  # the headline itself is judged, on the empty bands: no limit, so no verdict
        chosen, runner.run(chosen, "pairs", **runner.headline("pairs")), no_band, table
    )["verdict"] == assessment.NOTHING


def test_run_backtest_judges_every_headline_book_and_writes_the_grid(frozen, capsys, tmp_path):
    assert run_backtest.main(["--baselines", "2", "--workers", "1"]) == 0
    first = capsys.readouterr().out
    files = {path.name: path for path in frozen.glob("backtest_*.csv")}

    assert set(files) == {
        *(f"backtest_{name}_{kind}.csv" for name in strategies.STRATEGIES for kind in ("measures", "months", "pairs")),
        "backtest_grid.csv", "backtest_baselines.csv", "backtest_verdict.csv",
    }
    assert first.count("== The verdict: each headline book, traded from ") == 1
    heading = next(line for line in first.splitlines() if line.startswith("== The verdict:"))
    assert heading.endswith("against 2 books a band of each of the protocol's two bands ==")
    rows = [re.split(r"  +", line.strip()) for line in first.split(heading)[1].splitlines()]
    rows = [row for row in rows if row[0] in ("Delayed pairs", "Inverse pairs", "The pairs rule")]
    verdict = pd.read_csv(files["backtest_verdict.csv"])
    assert [row[0] for row in rows] == ["Delayed pairs", "Inverse pairs", "The pairs rule"]
    assert verdict["strategy"].tolist() == ["delayed", "inverse", "pairs"]
    assert verdict["spy_sharpe"].nunique() == 1 and verdict["traded_from"].nunique() == 1
    assert f"traded from {verdict['traded_from'].iloc[0]} to {verdict['traded_to'].iloc[0]}," in heading
    for cells, (_, row) in zip(rows, verdict.iterrows()):
        assert cells[7] == ("yes" if row["guard"] else "no") and cells[8] == row["verdict"]
        assert cells[8] in (assessment.BEATS, assessment.IMPROVES, assessment.NOTHING)
        assert cells[6] == f"{row['spy_sharpe']:.2f}" and cells[3] == f"{row['lower']:.2f}"
        assert row["random_books"] == row["sector_books"] == 2
    for name in strategies.STRATEGIES:
        assert f"{backtest_report.TITLE[name]}, random band: 2 books holding" in first
        assert f"{backtest_report.TITLE[name]}, sector band: 2 books holding" in first
    grid = pd.read_csv(files["backtest_grid.csv"])
    assert len(grid) == 24 * len(backtest.HEDGES) * len(strategies.STRATEGIES) and "verdict" not in grid.columns
    assert grid["headline"].sum() == len(backtest.HEDGES) * len(strategies.STRATEGIES) and (grid["n"] == 25).any()
    assert len(pd.read_csv(files["backtest_baselines.csv"])) == 2 * 2 * len(strategies.STRATEGIES)

    out = tmp_path / "pairs"
    argv = ["--strategy", "pairs", "--baselines", "1", "--workers", "1", "--out", str(out)]
    assert run_backtest.main(argv) == 0
    single = capsys.readouterr().out
    assert sorted(path.name for path in tmp_path.glob("pairs_*.csv")) == [
        "pairs_baselines.csv", "pairs_grid.csv", "pairs_measures.csv", "pairs_months.csv", "pairs_pairs.csv",
        "pairs_verdict.csv",
    ]
    assert single.count("== The verdict: each headline book, traded from ") == 1
    assert "against 1 book a band of each of the protocol's two bands ==" in single
    assert run_backtest.main(argv) == 0 and capsys.readouterr().out == single  # the same seed: the same books
    pd.testing.assert_frame_equal(  # its first draw and its grid are the full run's own for the pairs rule
        pd.read_csv(out.parent / "pairs_baselines.csv"),
        pd.read_csv(files["backtest_baselines.csv"]).query("strategy == 'pairs' and draw == 0").reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(out.parent / "pairs_grid.csv"), grid.query("strategy == 'pairs'").reset_index(drop=True)
    )
    own = ["sharpe_spy", "sharpe_universe", "lower", "lower_hedge", "spy_sharpe", "alpha_spy", "with_book_wealth"]
    pd.testing.assert_frame_equal(
        pd.read_csv(out.parent / "pairs_verdict.csv")[own], verdict.loc[verdict["strategy"] == "pairs", own].reset_index(drop=True)
    )


def test_the_verdict_table_shows_each_book_against_spy_and_both_bands():
    nothing = assessment.NOTHING
    verdicts = pd.DataFrame(
        {
            "strategy": ["delayed", "pairs"],
            "sharpe_spy": [-5.40, -0.17], "sharpe_universe": [-5.21, -0.19], "lower": [-5.40, -0.19],
            "random_limit": [0.55, 0.38], "sector_limit": [0.51, 0.72],
            "random_books": [500, 500], "sector_books": [500, 500],
            "spy_sharpe": [0.76, 0.76], "universe_sharpe": [0.79, 0.79],
            "lower_hedge": ["spy", "universe"], "guard": [False, False], "verdict": [nothing, nothing],
            "alpha_spy": [-0.124, 0.001], "alpha_t_spy": [-3.1, 0.06],
            "alpha_universe": [-0.131, -0.002], "alpha_t_universe": [-3.3, -0.14],
            "spy_wealth": [8.83, 8.83], "with_book_sharpe": [-1.2, 0.44], "with_book_wealth": [4.1, 11.4],
            "first_half": [-0.62, 0.09], "second_half": [-0.58, 0.15],
            "traded_from": ["2010-01-04", "2010-01-04"], "traded_to": ["2026-11-30", "2026-11-30"],
            "random_turnover": [123.9, 17.6], "sector_turnover": [121.0, 16.9],
            "random_without_sharpe": [0, 0], "sector_without_sharpe": [0, 0],
        }
    )

    text = backtest_report.format_verdict(verdicts)

    rows = [re.split(r"  +", line.strip()) for line in text.splitlines()]
    by_name = {row[0]: row[1:] for row in rows}
    assert by_name["Delayed pairs"] == ["-5.40", "-5.21", "-5.40", "0.55", "0.51", "0.76", "no", nothing]
    assert by_name["The pairs rule"] == ["-0.17", "-0.19", "-0.19", "0.38", "0.72", "0.76", "no", nothing]
    assert "== The verdict: each headline book, traded from 2010-01-04 to 2026-11-30, against 500 books a band" in text
    assert "A random book turns over 123.9x a year (the median), a sector-matched one 121.0x" in text
    assert "A random book turns over 17.6x a year (the median), a sector-matched one 16.9x" in text
    assert "no Sharpe" not in text
    short = backtest_report.format_verdict(verdicts.assign(random_without_sharpe=3, sector_without_sharpe=[0, 1]))
    assert "Delayed pairs: 3 of the random band's draws and 0 of the sector-matched band's have no Sharpe" in short
    assert "The pairs rule: 3 of the random band's draws and 1 of the sector-matched band's have no Sharpe" in short
    for shown in (
        "Delayed pairs: after SPY and the sectors, -12.4% a year hedged with SPY (NW t -3.10), -13.1% hedged with the "
        "equal-weight universe (NW t -3.30)",
        "The pairs rule: after SPY and the sectors, +0.1% a year hedged with SPY (NW t 0.06), -0.2% hedged with the "
        "equal-weight universe (NW t -0.14)",
        "SPY alone over the run: Sharpe 0.76, 8.83 times the money; SPY plus the book's excess return: Sharpe -1.20, "
        "4.10 times. The book's excess return: -62.0% over the first half of the run, -58.0% over the second",
        "Sharpe 0.44, 11.40 times. The book's excess return: +9.0% over the first half of the run, +15.0% over the second",
        "its lower variant is the one hedged with SPY.", "its lower variant is the one hedged with the equal-weight universe.",
        "Beside the bands, over the same sessions: SPY's Sharpe 0.76, the equal-weight universe's 0.79.",
    ):
        assert shown in text, shown
    one = backtest_report.format_verdict(verdicts.assign(random_books=1, sector_books=1))
    assert "against 1 book a band" in one
    assert backtest_report.format_verdict(verdicts.assign(guard=True, verdict=assessment.BEATS)).count("yes") == 2
