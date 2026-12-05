"""The pairs rule (strategy 3): what it holds, read on closes built by hand,
and what the engine pays it under both executions."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from helpers import gbm_returns
from inverted_finder import backtest, backtest_report, formation, runner, strategies
from test_strategies import _every_month, _market

TWO = ["A", "B"]
SIGMA = 0.02 * np.sqrt(126.0 / 125.0)  # the sample standard deviation of a spread at +0.02 on 63 closes and -0.02 on 63
GAPS = (  # a session's open against the close before it: A, then B
    (0.004, -0.001), (-0.003, 0.002), (0.005, -0.003), (-0.002, 0.001),
    (0.003, 0.002), (-0.004, -0.001), (0.002, 0.003), (0.006, -0.002),
)
OPENED = [95.97, 95.0, 99.5, 100.1, 95.99, 104.3, 103.0, 100.0]  # A's closes d_1..d_8 in the first case
MOVED = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.2, 100.1]  # B's
NIGHT = backtest.BORROW_RATE / 365.0  # a night's borrow on one unit sold short


def _with_opens(closes: pd.DataFrame) -> pd.DataFrame:
    opens = closes.copy()
    for t, (gap_a, gap_b) in enumerate(GAPS[: len(closes) - 127]):
        for stock, gap in zip(TWO, (gap_a, gap_b)):
            opens.iloc[127 + t, opens.columns.get_loc(stock)] = closes.iloc[126 + t][stock] * (1.0 + gap)
    return opens


def _frames(month_a, month_b=MOVED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Closes and opens of A and B on business days: the 127 closes of a window, then eight sessions of a month.
    In the window A alternates 102 and 98 from 98 (63 of each among the 126 closes after the first) and B stays
    at 100, so each has a mean close of 100 and their spread a sample standard deviation of SIGMA."""
    days = pd.bdate_range("2025-01-02", periods=127 + len(month_a))
    closes = pd.DataFrame(
        {
            "A": np.concatenate([np.where(np.arange(127) % 2, 102.0, 98.0), month_a]),
            "B": np.concatenate([np.full(127, 100.0), month_b]),
        },
        index=days,
    )
    return closes, _with_opens(closes)


def _pair() -> pd.DataFrame:
    return pd.DataFrame(
        {"rank": [1], "first": ["A"], "second": ["B"], "lag": [0], "strength": [0.9], "correlation": [0.9], "rank_strength": [0.9]}
    )


def _none() -> pd.DataFrame:
    return _pair().iloc[:0]


def _run(closes, opens, formed, selection, execution, cost_bps=0.0, names=None):
    """The rule over books formed on the dates in `formed`, each trading up to the next of them: unhedged, a
    book of one pair, entered at two sigmas, in the order they trade. `names` gives the stocks a book may trade."""
    books, months = [], []
    for k, day in enumerate(formed):
        day = pd.Timestamp(day)
        stop = pd.Timestamp(formed[k + 1]) if k + 1 < len(formed) else closes.index[-1] + pd.Timedelta(days=1)
        traded = closes.index[(closes.index > day) & (closes.index <= stop)]  # up to the next formation close, it included
        tickers = TWO if names is None else names[k]
        window = closes.loc[:day].tail(127)[tickers]
        returns = window.pct_change().dropna()  # the 126 returns that end at the formation close
        sessions = traded.insert(0, day)
        price, opening = closes.loc[sessions, tickers].to_numpy(), opens.loc[sessions, tickers].to_numpy()
        zero = backtest.Hedge(*[np.zeros(len(traded))] * 3)
        flat = np.zeros(len(tickers))
        books.append(formation.Book(day, traded, tickers, returns, None, returns.std(ddof=1).to_numpy(), flat, flat))
        months.append(
            backtest.Month(
                traded, opening[1:] / price[:-1] - 1.0, price[1:] / opening[1:] - 1.0, zero, zero,
                np.zeros(len(traded)), np.ones(len(traded)),
            )
        )
    held, plans = strategies.pairs_books(books, months, selection, 2.0, execution)
    return backtest.simulate(list(zip(books, months, plans)), "none", 1, cost_bps), held


def _two(month_a, month_b=None):
    """Two books of four sessions over the eight sessions of closes."""
    closes, opens = _frames(month_a, [100.0] * 8 if month_b is None else month_b)
    return closes, opens, [closes.index[126], closes.index[130]]


def _pieces(closes: pd.DataFrame, opens: pd.DataFrame, names=TWO) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each session's pieces from the close before its open, row 0 being d_1: the night, the day, and both."""
    close, opening = closes[names].to_numpy()[126:], opens[names].to_numpy()[126:]  # the formation close, then the sessions
    night = opening[1:] / close[:-1] - 1.0
    day = close[1:] / opening[1:] - 1.0
    return night, day, (1.0 + night) * (1.0 + day) - 1.0


def _pair_return(pieces, first: int, last: int, execution: str) -> float:
    """What one unit long of A and short of B earns, as the engine books it, session by session: from the
    close of session `first` to the close of session `last` under "close", from the open of the first to the
    open of the last under "open". A session entered at an open earns its day, one slept into earns night and
    day, one left at its open earns its night."""
    night, day, whole = pieces
    if execution == "close":
        rows = whole[first:last]
    else:
        rows = [day[first - 1], *whole[first : last - 1], night[last - 1]]
    return sum(row[0] - row[1] for row in rows)


def test_the_rule_opens_beyond_two_sigmas_and_closes_back_through_its_mean():
    after = strategies._after
    for read, expected in ((-2.5, 1.0), (-2.0, 0.0), (-0.3, 0.0), (2.0, 0.0), (2.5, -1.0)):
        assert after(0.0, read, 2.0) == expected  # beyond two sigmas, not at two
    assert after(1.0, -0.4, 2.0) == 1.0 and after(1.0, 0.0, 2.0) == 0.0  # long the lower stock until the spread is back at its mean
    assert after(-1.0, 0.4, 2.0) == -1.0 and after(-1.0, 0.0, 2.0) == 0.0
    assert after(1.0, 2.5, 2.0) == -1.0 and after(-1.0, -2.5, 2.0) == 1.0  # a leap to the other side: reopened there
    assert after(1.0, float("nan"), 2.0) == 1.0 and after(0.0, float("nan"), 2.0) == 0.0  # a spread that cannot be read


def test_a_pair_is_traded_on_the_spread_of_its_closes():
    # The spread in sigmas of SIGMA at the closes d_1..d_7: -2.01, -2.49, -0.25, +0.05, -1.997 (just inside two,
    # with the sample standard deviation), +2.04, +1.44. B moves on the last two sessions, so both legs are followed.
    closes, opens = _frames(OPENED, MOVED)
    _, (held,) = _run(closes, opens, [closes.index[126]], [_pair()], "close")

    assert held.rows.tolist() == [
        [0.0, 0.0], [1.0, -1.0], [1.0, -1.0], [1.0, -1.0], [0.0, 0.0], [0.0, 0.0], [-1.0, 1.0], [-1.0, 1.0],
    ]
    assert held.carried == {("A", "B"): -1.0}  # held at the close of d_8, which the next book reads
    pair = held.pairs
    assert list(pair.columns) == [*strategies.PAIR_COLUMNS, *strategies.EXTRAS["pairs"]]
    assert pair[["entries", "exits", "sessions", "at_end"]].iloc[0].tolist() == [2, 1, 5, "open"]
    month = closes[TWO].iloc[126:135].pct_change().dropna()
    assert pair["realised"].iloc[0] == pytest.approx(np.corrcoef(month["A"], month["B"])[0, 1])

    other, opening = _frames([*OPENED[:6], 100.0, 100.0], MOVED)  # back through its mean at d_7
    _, (held,) = _run(other, opening, [other.index[126]], [_pair()], "close")
    assert held.rows.tolist()[6:] == [[-1.0, 1.0], [0.0, 0.0]] and held.carried == {}
    assert held.pairs[["entries", "exits", "sessions", "at_end"]].iloc[0].tolist() == [2, 2, 4, "closed"]


def test_under_the_close_execution_a_pairs_position_earns_from_close_to_close():
    closes, opens = _frames(OPENED, MOVED)
    whole = _pieces(closes, opens)[2]
    pair = whole[:, 0] - whole[:, 1]  # one unit long of A and short of B over a session, close to close

    # opened at the close of d_1 and closed at that of d_4; opened the other way at d_6 and still held at d_8
    expected = [0.0, *pair[1:4], 0.0, 0.0, *(-pair[6:8])]
    daily, _ = _run(closes, opens, [closes.index[126]], [_pair()], "close")
    assert daily["gross"].to_numpy() == pytest.approx(expected)
    assert (daily["overnight"] + daily["intraday"]).to_numpy() == pytest.approx(expected)
    assert daily["borrow"].sum() == pytest.approx(5 * NIGHT)  # B sold short over three nights, then A over two
    assert daily["excess"].sum() == pytest.approx(sum(expected) - 5 * NIGHT)

    daily, _ = _run(closes, opens, [closes.index[126]], [_pair()], "close", cost_bps=10.0)
    assert daily["cost"].to_numpy() == pytest.approx([0.002, 0.0, 0.0, 0.002, 0.0, 0.002, 0.0, 0.002])
    assert daily["turnover"].sum() == 8.0  # in, out, in, and the exit charged because the data ends


def test_under_the_open_execution_a_pairs_position_is_held_open_to_open():
    closes, opens = _frames(OPENED, MOVED)
    daily, _ = _run(closes, opens, [closes.index[126]], [_pair()], "open")
    pieces = _pieces(closes, opens)
    _, day_of, whole = pieces

    first = _pair_return(pieces, 2, 5, "open")  # the open of d_2 to the open of d_5
    second = -((day_of[6][0] - day_of[6][1]) + (whole[7][0] - whole[7][1]))  # the open of d_7 to the last close
    gross, night, day = (daily[name].to_numpy() for name in ("gross", "overnight", "intraday"))
    assert gross[1:5].sum() == pytest.approx(first) and gross[6:].sum() == pytest.approx(second)
    assert gross[[0, 5]] == pytest.approx([0.0, 0.0])
    assert night[[1, 6]] == pytest.approx([0.0, 0.0])  # entered at an open: no night before it
    assert day[4] == pytest.approx(0.0) and night[4] == pytest.approx(0.003 - 0.002)  # left at an open: its night, no day
    assert daily["borrow"].sum() == pytest.approx(4 * NIGHT)  # B short over three nights, the last into the open it is bought at; then A over one

    daily, _ = _run(closes, opens, [closes.index[126]], [_pair()], "open", cost_bps=10.0)
    assert daily["cost"].to_numpy() == pytest.approx([0.0, 0.002, 0.0, 0.0, 0.002, 0.0, 0.002, 0.002])
    assert daily["turnover"].sum() == 8.0


def test_a_position_held_at_a_month_end_goes_on_uncharged_when_the_pair_is_selected_again():
    # Opened long at d_1 and still below its mean at the first book's last close. The next book selects the pair
    # again: the spread is back at that book's window mean at its third close, where the pair is closed.
    closes, _, formed = _two([95.97, 95.0, 99.5, 99.0, 98.0, 97.0, 0.0, 0.0])
    closes.iloc[133, 0] = closes["A"].iloc[5:131].mean()
    closes.iloc[134, 0] = 0.999 * closes["A"].iloc[133]
    opens = _with_opens(closes)
    pieces = _pieces(closes, opens)  # sessions 1 to 4 are d_1..d_4, 5 to 8 are e_1..e_4

    for execution in ("close", "open"):
        daily, held = _run(closes, opens, formed, [_pair(), _pair()], execution, cost_bps=10.0)
        assert held[0].carried == {("A", "B"): 1.0}
        assert held[1].rows.tolist() == [[1.0, -1.0]] * 3 + [[0.0, 0.0]]
        assert held[1].pairs[["entries", "exits", "at_end"]].iloc[0].tolist() == [0, 1, "closed"]
        gain, paid = (
            (_pair_return(pieces, 1, 7, "close"), [0, 6]) if execution == "close"  # the close of d_1 to that of e_3
            else (_pair_return(pieces, 2, 8, "open"), [1, 7])  # the open of d_2 to that of e_4
        )
        assert daily["gross"].sum() == pytest.approx(gain)
        assert daily["borrow"].sum() == pytest.approx(6 * NIGHT)  # B sold short through the month-end and on
        assert daily["turnover"].sum() == 4.0 and daily["cost"].sum() == pytest.approx(0.004)  # in once, out once
        assert [t for t, cost in enumerate(daily["cost"]) if cost > 0.0] == paid


def test_a_spread_that_never_comes_back_is_closed_at_the_month_end_and_its_loss_counted():
    # Opened short at d_1 with A at 104.3; A keeps rising. The next book does not select the pair.
    closes, opens, formed = _two([104.3, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0])
    pieces = _pieces(closes, opens)

    for execution in ("close", "open"):
        daily, held = _run(closes, opens, formed, [_pair(), _none()], execution, cost_bps=10.0)
        loss, paid = (
            (-_pair_return(pieces, 1, 4, "close"), [0, 4]) if execution == "close"  # to the month-end close, A at 107
            else (-_pair_return(pieces, 2, 5, "open"), [1, 4])  # to the next open
        )
        assert daily["gross"].sum() == pytest.approx(loss) and loss < 0.0
        assert daily["turnover"].sum() == 4.0 and daily["cost"].sum() == pytest.approx(0.004)  # closed and charged once
        assert [t for t, cost in enumerate(daily["cost"]) if cost > 0.0] == paid
        assert held[0].carried == {("A", "B"): -1.0} and held[1].carried == {}


def test_the_next_book_reads_the_last_close_and_can_close_the_position_there():
    # Opened long at d_1. A is at 100 at the first book's last close, above the next book's window mean: that
    # book, which reads this close as its own, closes the pair there and opens nothing afterwards.
    closes, opens, formed = _two([95.97, 95.0, 99.5, 100.0, 99.0, 98.0, 97.0, 96.0])
    pieces = _pieces(closes, opens)

    for execution in ("close", "open"):
        daily, held = _run(closes, opens, formed, [_pair(), _pair()], execution, cost_bps=10.0)
        assert held[1].rows.tolist() == [[0.0, 0.0]] * 4 and held[1].pairs["exits"].iloc[0] == 1
        gain, paid = (
            (_pair_return(pieces, 1, 4, "close"), [0, 4]) if execution == "close"  # closed at that close
            else (_pair_return(pieces, 2, 5, "open"), [1, 4])  # closed at the next open, its night earned
        )
        assert daily["gross"].sum() == pytest.approx(gain)
        assert daily["turnover"].sum() == 4.0 and [t for t, cost in enumerate(daily["cost"]) if cost > 0.0] == paid


def test_a_stock_the_next_book_cannot_trade_is_closed_where_that_book_starts():
    # Book 1 is long A and short B at its last close. The next book may trade B only: both legs are closed at
    # its first point, charged once, and earn no night after the month-end.
    closes, opens, formed = _two([95.97, 95.0, 99.5, 99.0, 98.0, 97.0, 96.0, 95.0])
    pieces = _pieces(closes, opens)
    _, day, whole = pieces

    for execution in ("close", "open"):
        daily, held = _run(closes, opens, formed, [_pair(), _none()], execution, cost_bps=10.0, names=[TWO, ["B"]])
        gain = (
            _pair_return(pieces, 1, 4, "close") if execution == "close"
            else sum(row[0] - row[1] for row in (day[1], whole[2], whole[3]))  # the open of d_2 to the month-end close
        )
        paid = [0, 4] if execution == "close" else [1, 4]
        assert daily["gross"].sum() == pytest.approx(gain)
        assert daily["turnover"].sum() == 4.0 and [t for t, cost in enumerate(daily["cost"]) if cost > 0.0] == paid
        assert held[0].carried == {("A", "B"): 1.0} and held[1].carried == {}


def test_a_stock_of_a_carried_pair_that_is_in_a_new_pair_keeps_its_night_and_the_new_pair_starts_at_the_open():
    # Book 1 is long A and short B at its last close, A at 95. Book 2 selects A with C instead and is long A again
    # from its formation close. A goes on holding, so A is not traded at the first open; B is bought there and C
    # sold. The old pair earns its last night, both legs; the new pair earns nothing before that open.
    closes, opens = _frames([95.97, 95.0, 95.5, 95.0, 100.0, 100.0, 100.0, 100.0])
    closes["C"] = [100.0] * 130 + [101.0, 98.98, 98.98, 98.98, 98.98]
    opens["C"] = closes["C"]
    opens.iloc[131, opens.columns.get_loc("C")] = 98.98  # C gaps down 2% at the open of the next book's first session
    formed, three = [closes.index[126], closes.index[130]], ["A", "B", "C"]

    def pair(first: str, second: str) -> pd.DataFrame:
        return pd.DataFrame(
            {"rank": [1], "first": [first], "second": [second], "lag": [0], "strength": [0.9], "correlation": [0.9], "rank_strength": [0.9]}
        )

    night_all, day, _ = _pieces(closes, opens, three)
    night, _, _ = _pieces(closes, opens)
    for new_pair in (pair("A", "C"), pair("C", "A")):  # A the first stock of the new pair, then the second
        daily, held = _run(closes, opens, formed, [_pair(), new_pair], "open", cost_bps=10.0, names=[three, three])

        assert held[0].carried == {("A", "B"): 1.0} and held[1].rows[0].tolist() == [1.0, 0.0, -1.0]
        assert held[1].rows[1:].tolist() == [[0.0, 0.0, 0.0]] * 3  # the spread back above its mean at that first close
        kept = _pair_return(_pieces(closes, opens), 2, 5, "open")  # A against B to the open of e_1, its last night included
        opened = (day[4][0] - day[4][2]) + (night_all[5][0] - night_all[5][2])  # A against C over e_1, to the open of e_2
        assert daily["gross"].sum() == pytest.approx(kept + opened)
        assert daily["overnight"].iloc[4] == pytest.approx(night[4][0] - night[4][1])  # the old pair's last night, both legs
        assert daily["turnover"].sum() == 6.0 and daily["cost"].sum() == pytest.approx(0.006)  # in, B out and C in, out
        assert [t for t, cost in enumerate(daily["cost"]) if cost > 0.0] == [1, 4, 5]


def test_a_carried_pair_that_the_next_book_reverses_earns_its_last_night_the_old_way_and_is_turned_over():
    # Book 1 is long A and short B from d_1 and holds the pair at its last close, A at 99.5: low against its own window,
    # high against the next book's, whose window is mostly book 1's month at 95. That book reads the close as its own,
    # closes the long and goes short the pair there. The old position earns its last night the old way and is turned
    # over at the first open, four units; the short then holds to the end of the data.
    closes, opens = _frames([95.97, *([95.0] * 121), 99.5, 99.0, 99.0], [100.0] * 125)
    opens.iloc[250, opens.columns.get_loc("A")] = 99.5 * 1.003  # at the open of e_1, A gaps up 0.3% and B 0.2%
    opens.iloc[250, opens.columns.get_loc("B")] = 100.0 * 1.002
    formed = [closes.index[126], closes.index[249]]  # the second book is formed at the close of d_123
    pieces = _pieces(closes, opens)  # d_1..d_123 are sessions 1 to 123, e_1 and e_2 the sessions 124 and 125
    night, day, whole = pieces

    daily, held = _run(closes, opens, formed, [_pair(), _pair()], "open", cost_bps=10.0)

    assert held[0].carried == {("A", "B"): 1.0} and held[1].carried == {("A", "B"): -1.0}
    assert held[1].rows.tolist() == [[-1.0, 1.0]] * 2
    assert held[1].pairs[["entries", "exits", "at_end"]].iloc[0].tolist() == [0, 0, "open"]
    assert night[123][0] - night[123][1] == pytest.approx(0.001)  # the night built above, earned by the old way of the pair
    assert daily["overnight"].iloc[123] == pytest.approx(night[123][0] - night[123][1])
    turned = -(day[123][0] - day[123][1]) - (whole[124][0] - whole[124][1])  # short from the open of e_1 to the last close
    assert daily["gross"].sum() == pytest.approx(_pair_return(pieces, 2, 124, "open") + turned)
    assert daily["turnover"].iloc[123] == pytest.approx(4.0) and daily["cost"].iloc[123] == pytest.approx(0.004)
    assert [t for t, cost in enumerate(daily["cost"]) if cost > 0.0] == [1, 123, 124]  # in at d_2, turned over, out at the end
    assert daily["cost"].sum() == pytest.approx(0.008)


def _own(seed: int, length: int) -> np.ndarray:
    """A stock's own move that dies out: its effect on the price is stationary; its daily changes are returned."""
    level, shock = np.zeros(length), gbm_returns(seed, length, vol=0.004)
    for t in range(1, length):
        level[t] = 0.9 * level[t - 1] + shock[t]
    return np.diff(level, prepend=0.0)


def _swing_market(length: int = 900, noise: int = 11) -> dict:
    """Five pairs that move together, each on a market factor of its own, and whose relative price (the first
    stock's less the second's) swings out by 6% and is back four sessions later, every twenty sessions, over a
    small own move of each stock that dies out. Their daily correlation is about 0.65, inside what the pairs
    rule may trade. Plus `noise` stocks with no link, SPY and BIL."""
    series = {}
    for k in range(5):
        relative = np.zeros(length)
        for start in range(0, length - 5, 20):
            sign = 1.0 if (start // 20) % 2 == 0 else -1.0
            relative[start] = sign * 0.06
            relative[start + 1 : start + 5] = -sign * 0.015
        factor = gbm_returns(500 + k, length, vol=0.018)
        series[f"S{k}A"] = factor + 0.5 * relative + _own(570 + k, length)
        series[f"S{k}B"] = factor - 0.5 * relative + _own(580 + k, length)
    for k in range(noise):
        series[f"N{k}"] = gbm_returns(300 + k, length, vol=0.01)
    series["SPY"] = gbm_returns(900, length, vol=0.008)
    series["BIL"] = np.full(length, 0.0001)
    return series


@pytest.mark.parametrize("execution", ["close", "open"])
def test_a_planted_spread_that_swings_out_and_comes_back_pays(execution):
    chosen = _every_month(_swing_market())
    result = runner.run(chosen, "pairs", n=5, execution=execution, cost_bps=0.0, hedges=("none",))

    assert {(row.first, row.second) for row in result.pairs.itertuples()} == {(f"S{k}A", f"S{k}B") for k in range(5)}
    assert (result.pairs["correlation"] <= formation.SAME_ISSUER).all()
    assert result.pairs["entries"].sum() >= len(result.pairs) // 2  # a swing a pair-month, a few of them read by the next book
    assert backtest.measures(result.daily["none"])["excess_year"] > 0.10


def test_on_prices_with_no_link_between_stocks_the_pairs_rule_earns_nothing():
    chosen = _every_month(_market(length=1260, noise=101, planted=False))
    result = runner.run(chosen, "pairs", n=50, execution="close", cost_bps=0.0, hedges=("none",))

    assert result.pairs["entries"].sum() > 100  # it did trade
    assert abs(backtest.measures(result.daily["none"])["excess_year"]) < 0.02


def test_the_pairs_report_says_how_it_enters_and_what_the_rule_did():
    chosen = _every_month(_swing_market(length=330, noise=11))
    result = runner.run(chosen, "pairs", n=5, execution="close", cost_bps=10.0)
    text = backtest_report.format_result(result, chosen)

    assert text.startswith(
        "The pairs rule: at most 5 pairs a book, entries beyond 2 formation standard deviations of the spread, "
        "pairs above a 0.9 correlation left out, close execution, 10 bps a unit of change"
    )
    for shown in ("== whole period", "unhedged", "hedged with SPY", "Pairs a month", "Limits:", "What the rule did:"):
        assert shown in text, shown
    assert "Reported without a verdict" not in text and "stayed inverse" not in text
    assert "strongest quarter by rank" not in text  # that summary is the delayed strategy's
    assert f"{int(result.pairs['entries'].sum())} entries in {len(result.pairs)} pair-months" in text


def test_the_pairs_summary_counts_what_became_of_the_positions_held_at_a_month_end():
    # Book 1 holds (A, B) and (E, F) at its last close: book 2 takes (A, B) on and not (E, F). Book 2 holds (A, B)
    # and (C, G): book 3 takes neither on. Book 3 holds (H, I) when the data ends.
    first, second, third = (pd.Timestamp(day) for day in ("2025-01-31", "2025-02-28", "2025-03-31"))
    pairs = pd.DataFrame(
        {
            "formed_on": [first] * 3 + [second] * 2 + [third],
            "first": ["A", "C", "E", "A", "C", "H"],
            "second": ["B", "D", "F", "B", "G", "I"],
            "correlation": [0.8, 0.7, 0.6, 0.75, 0.65, 0.9],
            "realised": [0.5, 0.1, -0.3, 0.2, np.nan, 0.4],
            "entries": [2, 0, 1, 1, 3, 0],
            "exits": [1, 0, 1, 1, 2, 0],
            "sessions": [10, 0, 5, 4, 9, 0],
            "at_end": ["open", "closed", "open", "open", "open", "open"],
        }
    )
    books = [
        SimpleNamespace(formed_on=formed, traded=pd.bdate_range("2025-02-03", periods=20))
        for formed in (first, second, third)
    ]
    result = SimpleNamespace(pairs=pairs, books=books, strategy="pairs")

    lines = backtest_report._pairs_summary(result)

    assert (
        "  5 pairs: formation median 0.750, realised median +0.200; realised above 0.2 for 40% of the pairs, "
        "below -0.2 for 20%" in lines
    )
    assert "  7 entries in 6 pair-months; a position held on 23% of the pair-sessions" in lines
    assert "  held at the last close of their book: 83% of the pair-months" in lines
    assert lines[-1].endswith(
        "selected again: 1; closed where the next book starts, not selected again: 3; still held when the data ended: 1"
    )
