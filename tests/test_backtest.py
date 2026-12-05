from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers import gbm_returns, make_closes
from inverted_finder import backtest, formation, history

DAYS = pd.bdate_range("2025-01-30", periods=6)
CLOSING = pd.DataFrame(
    {
        "A": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
        "B": [50.0, 49.5, 50.0, 50.5, 49.0, 51.0],
        "C": [20.0, 20.0, 20.5, 20.0, 21.0, 20.5],
        "SPY": [400.0, 404.0, 402.0, 406.0, 410.0, 408.0],
        "BIL": 100.0 * 1.0001 ** np.arange(6),
    },
    index=DAYS,
)
OPENING = pd.DataFrame(
    {
        "A": [100.0, 100.5, 101.5, 102.5, 103.5, 104.5],
        "B": [50.0, 50.2, 49.8, 50.1, 50.3, 49.2],
        "C": [20.0, 20.1, 20.2, 20.4, 20.1, 20.8],
        "SPY": [400.0, 402.0, 403.0, 404.0, 408.0, 409.0],
        "BIL": 100.0 * 1.0001 ** np.arange(6),
    },
    index=DAYS,
)
SOURCE = history.History(
    open=OPENING,
    close=CLOSING,
    members=pd.DataFrame({"security": "", "sector": "Test", "joined": pd.Series(dtype="datetime64[ns]")}),
    frozen_on="test",
    path=Path("none"),
)
BETA = [1.5, 0.5, 1.0]
BETA_UNIVERSE = [1.2, 0.8, 1.0]
LONG_A_SHORT_B = np.array([[1.0, -1.0, 0.0]])


def _book(sessions, beta=BETA, beta_universe=BETA_UNIVERSE) -> formation.Book:
    """A book by hand: `sessions[0]` is its formation close, the rest its trading month."""
    return formation.Book(
        formed_on=pd.Timestamp(sessions[0]),
        traded=pd.DatetimeIndex(sessions[1:]),
        tickers=["A", "B", "C"],
        returns=None,
        scan=None,
        vol=None,
        beta=np.array(beta, dtype=float),
        beta_universe=np.array(beta_universe, dtype=float),
    )


def _run(book, decided, execution="close", hedge="none", size=1):
    plan = backtest.one_day(decided, execution)
    return backtest.simulate([(book, backtest.month_of(SOURCE, book), plan)], hedge=hedge, size=size)


def _c(ticker: str, day: int) -> float:
    return CLOSING[ticker].iloc[day]


def _o(ticker: str, day: int) -> float:
    return OPENING[ticker].iloc[day]


def _leg(ticker: str, day: int) -> tuple[float, float]:
    """What one long unit of a stock earns over session `DAYS[day]`: from the
    close before to the open, then from the open to the close on the value
    the night left."""
    night = _o(ticker, day) / _c(ticker, day - 1) - 1.0
    return night, (1.0 + night) * (_c(ticker, day) / _o(ticker, day) - 1.0)


def _inside(ticker: str, day: int) -> float:
    return _c(ticker, day) / _o(ticker, day) - 1.0


def _three_days() -> np.ndarray:
    """Long A and short B from two closes, then nothing."""
    return np.array([[1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])


def test_under_the_close_execution_a_position_earns_close_to_close_in_two_parts():
    book = _book(DAYS[:4])
    month = backtest.month_of(SOURCE, book)

    daily = _run(book, _three_days())

    a = [_leg("A", day) for day in (1, 2, 3)]
    b = [_leg("B", day) for day in (1, 2, 3)]
    np.testing.assert_allclose(month.overnight[:, 0], [part[0] for part in a])  # the month's own pieces
    np.testing.assert_allclose(month.intraday[:, 0], [_inside("A", day) for day in (1, 2, 3)])
    np.testing.assert_allclose(month.nights, [1.0, 3.0, 1.0])
    np.testing.assert_allclose(daily["cash"], [0.0001] * 3)
    np.testing.assert_allclose(daily["overnight"], [a[0][0] - b[0][0], a[1][0] - b[1][0], 0.0])
    np.testing.assert_allclose(daily["intraday"], [a[0][1] - b[0][1], a[1][1] - b[1][1], 0.0])
    # in at the close of d_0, which the book's first session carries; out at the close of d_1, paid that day
    np.testing.assert_allclose(daily["cost"], [0.002, 0.002, 0.0])
    np.testing.assert_allclose(daily["borrow"], [0.005 / 365, 0.005 * 3 / 365, 0.0])  # one unit short: a night, then a weekend
    np.testing.assert_allclose(
        daily["excess"],
        [
            a[0][0] - b[0][0] + a[0][1] - b[0][1] - 0.002 - 0.005 / 365,
            a[1][0] - b[1][0] + a[1][1] - b[1][1] - 0.002 - 0.005 * 3 / 365,
            0.0,
        ],
    )
    np.testing.assert_allclose(daily["total"], [(1.0 + x) * 1.0001 - 1.0 for x in daily["excess"]])
    np.testing.assert_allclose(daily["gross_exposure"], [2.0, 2.0, 0.0])  # in pair units of a one-pair book
    np.testing.assert_allclose(daily["turnover"], [2.0, 2.0, 0.0])
    assert list(daily.index) == list(DAYS[1:4])
    assert (daily.loc[DAYS[3], ["overnight", "intraday", "cost", "borrow", "excess"]] == 0.0).all()


def test_under_the_open_execution_a_one_day_position_earns_that_session_only():
    daily = _run(_book(DAYS[:4]), _three_days(), execution="open")

    inside = [_inside("A", day) - _inside("B", day) for day in (1, 2)]
    np.testing.assert_allclose(daily["intraday"], [*inside, 0.0])
    np.testing.assert_allclose(daily["overnight"], np.zeros(3))  # nothing is held overnight
    np.testing.assert_allclose(daily["cost"], [0.004, 0.004, 0.0])  # in at the open and out at the close, every day it is held
    np.testing.assert_allclose(daily["borrow"], np.zeros(3))
    np.testing.assert_allclose(daily["total"], (1.0 + daily["intraday"] - daily["cost"]) * 1.0001 - 1.0)


def test_an_interval_is_awake_only_until_the_close_it_is_held_through():
    # Held from the formation close to the open of d_1 only: the night into d_1, then nothing. Held again from the
    # close of d_1 to the open of d_3: the nights into d_2 and d_3, the day of d_2, and no day on d_3.
    book = _book(DAYS[:5])
    row = np.array([1.0, -1.0, 0.0])
    plan = backtest.Plan()
    plan.intervals.extend([((0, backtest.CLOSE), (1, backtest.OPEN), row), ((1, backtest.CLOSE), (3, backtest.OPEN), row)])

    daily = backtest.simulate([(book, backtest.month_of(SOURCE, book), plan)], hedge="none", size=1)

    a, b = ([_leg("A", day) for day in (1, 2, 3)], [_leg("B", day) for day in (1, 2, 3)])
    np.testing.assert_allclose(daily["overnight"], [a[0][0] - b[0][0], a[1][0] - b[1][0], a[2][0] - b[2][0], 0.0])
    np.testing.assert_allclose(daily["intraday"], [0.0, a[1][1] - b[1][1], 0.0, 0.0])
    np.testing.assert_allclose(daily["gross_exposure"], [0.0, 2.0, 0.0, 0.0])  # held through d_2 only


def test_a_pair_is_the_size_of_the_book_over_n():
    daily = _run(_book(DAYS[:4]), _three_days(), size=25)

    a, b = _leg("A", 1), _leg("B", 1)
    np.testing.assert_allclose(daily["gross"].iloc[0], (a[0] + a[1] - b[0] - b[1]) / 25)
    np.testing.assert_allclose(daily["cost"].iloc[0], 0.002 / 25)
    np.testing.assert_allclose(daily["gross_exposure"], [2.0 / 25, 2.0 / 25, 0.0])


def test_the_hedge_is_minus_the_position_times_beta_for_both_instruments():
    book = _book(DAYS[:4])
    decided = _three_days()

    spy = _run(book, decided, hedge="spy")
    equal = _run(book, decided, hedge="universe")

    # long one of A and short one of B: 1.5 - 0.5 = 1, so the hedge is short one SPY
    assert book.beta @ decided[0] == 1.0 and book.beta_universe @ decided[0] == pytest.approx(0.4)
    spy_parts = [_leg("SPY", day) for day in (1, 2)]
    np.testing.assert_allclose(spy["hedge_units"], [-1.0, -1.0, 0.0])
    np.testing.assert_allclose(spy["hedge_overnight"], [-part[0] for part in spy_parts] + [0.0])
    np.testing.assert_allclose(spy["hedge_intraday"], [-part[1] for part in spy_parts] + [0.0])
    np.testing.assert_allclose(spy["cost"], [0.0021, 0.0021, 0.0])  # two units of stock at 10 bps, one of hedge at 1 bp, in and out
    np.testing.assert_allclose(spy["borrow"], [2 * 0.005 / 365, 2 * 0.005 * 3 / 365, 0.0])  # the hedge is short too
    np.testing.assert_allclose(
        spy["excess"],
        spy["overnight"] + spy["intraday"] + spy["hedge_overnight"] + spy["hedge_intraday"] - spy["cost"] - spy["borrow"],
    )

    # the equal-weight portfolio of A, B and C: what one unit of it earns, times -0.4
    stocks = [[_leg(ticker, day) for ticker in "ABC"] for day in (1, 2)]
    np.testing.assert_allclose(equal["hedge_units"], [-0.4, -0.4, 0.0])
    np.testing.assert_allclose(equal["hedge_overnight"], [-0.4 * sum(part[0] for part in day) / 3 for day in stocks] + [0.0])
    np.testing.assert_allclose(equal["hedge_intraday"], [-0.4 * sum(part[1] for part in day) / 3 for day in stocks] + [0.0])
    np.testing.assert_allclose(equal["cost"], [0.00204, 0.00204, 0.0])
    np.testing.assert_allclose(equal["borrow"], [1.4 * 0.005 / 365, 1.4 * 0.005 * 3 / 365, 0.0])
    pd.testing.assert_frame_equal(spy[["overnight", "intraday"]], equal[["overnight", "intraday"]])


def test_costs_fall_on_the_change_in_net_position_across_pairs_and_month_ends():
    first = _book(DAYS[:3])  # formed at d_0, trades d_1 and d_2
    second = _book(DAYS[2:5], beta=[1.0, 1.0, 1.0])  # formed at d_2, trades d_3 and d_4
    held = np.array([[1.0, -1.0, 0.0], [1.0, -1.0, 0.0]])
    swapped = np.array([[1.0, -1.0, 0.0], [1.0, 0.0, -1.0]])  # A stays; B gives way to C
    reversed_ = np.array([[-1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])

    def run(first_rows, second_rows, hedge="none"):
        books = [(book, backtest.month_of(SOURCE, book), backtest.one_day(rows, "close")) for book, rows in ((first, first_rows), (second, second_rows))]
        return backtest.simulate(books, hedge=hedge, size=1)

    # A cost sits on the session it is paid in, except a book's entry at its
    # formation close, which its first session carries.
    continued = run(held, held)
    np.testing.assert_allclose(continued["cost"], [0.002, 0.0, 0.0, 0.002])  # in once; the month-end and the same pair again cost nothing; the exit is charged
    np.testing.assert_allclose(continued["turnover"], [2.0, 0.0, 0.0, 2.0])
    # reversed at the month-end (four units), closed out at the close of d_3, so nothing is left to exit
    np.testing.assert_allclose(run(held, reversed_)["cost"], [0.002, 0.0, 0.006, 0.0])
    # B out and C in at the close of d_1: A is not charged again; back to A and B at the month-end
    np.testing.assert_allclose(run(swapped, held)["cost"], [0.004, 0.0, 0.002, 0.002])
    np.testing.assert_allclose(run(swapped, held)["turnover"], [4.0, 0.0, 2.0, 2.0])
    hedged = run(held, held, hedge="spy")
    np.testing.assert_allclose(hedged["cost"], [0.0021, 0.0, 0.0001, 0.002])  # the new book's betas move the hedge at the month-end


def test_a_stock_the_next_book_cannot_trade_is_closed_and_charged_at_its_first_event():
    first = _book(DAYS[:3])  # formed at d_0, trades d_1 and d_2: long A and short B, both held at its last close
    second = _book(DAYS[2:5])
    second = formation.Book(  # formed at d_2: its universe has A and C only; with A alone the hedge is the same one unit
        second.formed_on, second.traded, ["A", "C"], second.returns, second.scan, second.vol,
        np.array([1.0, 1.0]), np.array([1.0, 1.0]),
    )
    held = np.array([[1.0, -1.0, 0.0], [1.0, -1.0, 0.0]])
    keeps_a = np.array([[1.0, 0.0], [0.0, 0.0]])  # A goes on being held; it is sold at the close of d_3

    def run(hedge: str):
        books = [
            (book, backtest.month_of(SOURCE, book), backtest.one_day(rows, "close"))
            for book, rows in ((first, held), (second, keeps_a))
        ]
        return backtest.simulate(books, hedge=hedge, size=1)

    a = [_leg("A", day) for day in (1, 2, 3)]
    for hedge, unit in (("none", 0.0), ("spy", 0.0001)):  # a unit of hedge, in with the position and out with A
        daily = run(hedge)
        # in at the close of d_0; at the close of d_2, B is bought back and A, kept, is not charged again; A is sold at the close of d_3
        np.testing.assert_allclose(daily["cost"], [0.002 + unit, 0.0, 0.002 + unit, 0.0])
        np.testing.assert_allclose(daily["turnover"], [2.0, 0.0, 2.0, 0.0])
        np.testing.assert_allclose(daily["gross"][2:], [a[2][0] + a[2][1], 0.0])  # B earns nothing after the month-end


def test_a_stock_that_stops_trading_is_held_at_its_last_price():
    closing, opening = CLOSING.copy(), OPENING.copy()
    closing.loc[DAYS[3]:, "B"] = np.nan  # B's last price is its close of d_2
    opening.loc[DAYS[3]:, "B"] = np.nan
    source = history.History(open=opening, close=closing, members=SOURCE.members, frozen_on="test", path=Path("none"))
    book = _book(DAYS[:5])
    decided = np.array([[1.0, -1.0, 0.0]] * 3 + [[0.0, 0.0, 0.0]])

    held = backtest.simulate(
        [(book, backtest.month_of(source, book), backtest.one_day(decided, "close"))], "none", 1
    )
    inside = backtest.simulate(
        [(book, backtest.month_of(source, book), backtest.one_day(decided, "open"))], "none", 1
    )

    np.testing.assert_allclose(held["overnight"].iloc[2:4], [_leg("A", 3)[0], 0.0])  # A alone: B earns nothing after d_2
    np.testing.assert_allclose(held["intraday"].iloc[2:4], [_leg("A", 3)[1], 0.0])
    np.testing.assert_allclose(inside["intraday"].iloc[2:4], [_inside("A", 3), 0.0])
    assert not held.isna().any().any() and not inside.isna().any().any()


def test_borrow_falls_on_the_short_units_only():
    decided = np.array([[2.0, -1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    bare = _run(_book(DAYS[:4]), decided)
    hedged = _run(_book(DAYS[:4]), decided, hedge="spy")

    np.testing.assert_allclose(bare["borrow"], [0.005 / 365, 0.0, 0.0])  # one unit short against two long
    np.testing.assert_allclose(hedged["hedge_units"], [-2.5, 0.0, 0.0])  # 2 x 1.5 - 0.5, all of it short
    np.testing.assert_allclose(hedged["borrow"], [3.5 * 0.005 / 365, 0.0, 0.0])


def test_the_newey_west_t_statistic_matches_a_hand_worked_example():
    # The mean of 1, 2, 3, 4 with one lag: 2.5 over a standard error of 0.625.
    assert backtest.newey_west_t([1.0, 2.0, 3.0, 4.0], lag=1) == pytest.approx(4.0)
    # With no lag the variance is the sum of squared deviations over n (10 over 5), that over n again.
    assert backtest.newey_west_t([1.0, 2.0, 3.0, 4.0, 5.0], lag=0) == pytest.approx(3.0 / sqrt(2.0 / 5.0))
    assert np.isnan(backtest.newey_west_t([0.0, 0.0, 0.0]))


def test_measures_equal_hand_computed_values():
    excess = np.array([0.02, -0.01, 0.015, 0.005, 0.01])
    cash = np.full(5, 0.0001)
    daily = pd.DataFrame(
        {
            "excess": excess,
            "cash": cash,
            "cost": 0.0001,
            "borrow": 0.00002,
            "turnover": 0.5,
            "gross_exposure": 1.5,
            "net_exposure": 0.0,
            "hedge_units": -0.25,
        },
        index=pd.bdate_range("2025-01-02", periods=5),
    )
    daily["total"] = (1.0 + excess) * (1.0 + cash) - 1.0
    market = pd.Series([0.01, 0.02, -0.01, 0.0, 0.005], index=daily.index)

    got = backtest.measures(daily, spy=market)

    years = 5 / 252
    mean, deviation = excess.mean(), excess.std(ddof=1)
    daily_sharpe = mean / deviation
    sharpe = daily_sharpe * sqrt(252)
    error = sqrt((1.0 + daily_sharpe * daily_sharpe / 2.0) / 5) * sqrt(252)  # the standard error of a Sharpe is written for one period: here a session, carried to a year
    wealth = in_all = peak = 1.0
    worst = 0.0
    for above_cash, whole in zip(excess, daily["total"]):
        wealth *= 1.0 + above_cash
        in_all *= 1.0 + whole
        peak = max(peak, in_all)
        worst = min(worst, in_all / peak - 1.0)
    off = excess - mean

    def kernel(gap: int) -> float:  # Bartlett: 1 at no lag, falling to zero one step past the lag
        return max(0.0, 1.0 - gap / (lag + 1.0))

    lag = 2  # Newey and West's automatic lag for five observations
    long_run = sum(kernel(abs(t - s)) * off[t] * off[s] for t in range(5) for s in range(5)) / 5.0
    expected = {
        "days": 5.0,
        "years": years,
        "excess_year": wealth ** (1.0 / years) - 1.0,
        "total_year": in_all ** (1.0 / years) - 1.0,
        "mean_year": mean * 252,
        "volatility": deviation * sqrt(252),
        "sharpe": sharpe,
        "sharpe_low": sharpe - 1.96 * error,
        "sharpe_high": sharpe + 1.96 * error,
        "t_stat": mean / sqrt(long_run / 5.0),
        "drawdown": worst,
        "hit_rate": 0.8,
        "positive_months": 1.0,
        "cost_year": 0.0005 / years,
        "borrow_year": 0.0001 / years,
        "turnover_year": 2.5 / years,
        "gross_exposure": 1.5,
        "net_exposure": 0.0,
        "hedge_units": -0.25,
        "beta_spy": np.cov(excess, market.to_numpy(), ddof=1)[0, 1] / market.var(),
        "correlation_spy": np.corrcoef(excess, market.to_numpy())[0, 1],
    }
    assert set(got) == set(backtest.MEASURES)
    for name, value in expected.items():
        assert got[name] == pytest.approx(value, rel=1e-12, abs=1e-15), name


def test_a_run_is_cut_into_the_protocol_s_periods_and_spy_is_measured_above_cash():
    days = pd.bdate_range("2009-12-31", "2026-11-30")
    closes = pd.DataFrame(
        {"SPY": 100.0 * np.cumprod(np.full(len(days), 1.0005)), "BIL": 100.0 * 1.0001 ** np.arange(len(days))},
        index=days,
    )
    source = history.History(
        open=closes.copy(),
        close=closes,
        members=SOURCE.members,
        frozen_on="test",
        path=Path("none"),
    )

    spy = backtest.benchmark(source)
    cuts = backtest.by_period(spy)

    assert spy.index[0] == days[1] and len(spy) == len(days) - 1  # from the last close of 2009
    np.testing.assert_allclose(spy["cash"], 0.0001) and np.testing.assert_allclose(spy["excess"], 0.0004)
    assert list(cuts) == ["whole", "2010-2017", "2018-2026", "2019-2026"]
    assert len(cuts["whole"]) == len(spy)
    for name, low, high, first in (("2010-2017", 2010, 2017, "2010-01-01"), ("2018-2026", 2018, 2026, "2018-01-01"), ("2019-2026", 2019, 2026, "2019-01-01")):
        cut = cuts[name]
        assert cut.index[0] >= pd.Timestamp(first) and cut.index[0].year == low and cut.index[-1].year == high
        assert len(cut) == sum(low <= year <= high for year in spy.index.year)

    whole = backtest.measures(cuts["whole"])  # a frame without the book's columns still measures
    assert whole["excess_year"] == pytest.approx(1.0004 ** 252 - 1.0) and whole["total_year"] == pytest.approx(1.0005 ** 252 - 1.0)
    assert np.isnan(whole["cost_year"]) and whole["drawdown"] == 0.0


def test_the_hedge_takes_the_market_out_of_a_book_on_synthetic_data():
    # SPY is the only common factor; every stock loads on it by a known amount.
    # Forty-eight stocks, because an equal-weight portfolio of a dozen would
    # be a noisy stand-in for the market.
    length = 900  # about three and a half years: one of formation, then monthly books
    factor = gbm_returns(900, length, vol=0.01)
    loadings = [0.5, 0.75, 1.0, 1.25, 1.5, 0.6, 0.9, 1.1, 1.4, 0.8, 1.2, 1.3] * 4
    series = {"SPY": factor, "BIL": np.full(length, 0.0001)}
    for k, loading in enumerate(loadings):
        series[f"B{k}"] = loading * factor + gbm_returns(600 + k, length, vol=0.01)
    closes = make_closes(series, start="2022-01-03")
    members = pd.DataFrame(
        {"security": "", "sector": "Test", "joined": pd.Timestamp("2000-01-01")},
        index=[f"B{k}" for k in range(len(loadings))],
    )
    members.index.name = "ticker"
    source = history.History(open=closes.copy(), close=closes, members=members, frozen_on="test", path=Path("none"))

    def always(book: formation.Book) -> tuple[formation.Book, backtest.Month, backtest.Plan]:
        # long the stock that loads 0.5 on the factor, short the one that loads 1.5, every day
        weights = np.array([1.0 if t == "B0" else -1.0 if t == "B4" else 0.0 for t in book.tickers])
        plan = backtest.one_day(np.tile(weights, (len(book.traded), 1)), "close")
        return book, backtest.month_of(source, book), plan

    books = [always(book) for book in formation.books(source, first=None, last=None)]
    assert len(books) >= 24
    market = backtest.benchmark(source)["excess"]

    bare = backtest.measures(backtest.simulate(books, "none", 1), spy=market)
    hedged = backtest.measures(backtest.simulate(books, "spy", 1), spy=market)
    equal = backtest.measures(backtest.simulate(books, "universe", 1), spy=market)

    assert abs(bare["correlation_spy"]) > 0.5 and abs(bare["beta_spy"]) > 0.3
    assert abs(hedged["correlation_spy"]) < 0.05 and abs(hedged["beta_spy"]) < 0.1
    assert abs(equal["correlation_spy"]) < 0.05
    assert hedged["volatility"] < bare["volatility"]
