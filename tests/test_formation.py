from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers import gbm_returns, make_closes
from inverted_finder import formation, history, lagged

START = "2024-01-02"
LENGTH = 330  # about fifteen months of business days
REFERENCES = ("SPY", "BIL")
PLANTED = {("LEAD", "FOLL", 3), ("L2", "F2", 1), ("L3", "F3", 2), ("L4", "F4", 5)}


def _market() -> dict:
    """Four planted leader-to-follower pairs at different lags, one positive
    pair at 0.8, one inverse pair, two lines of one company at 0.98 and eleven
    stocks with no link, plus SPY and BIL. No common factor: every stock is
    independent apart from the planted links."""
    series = {}
    for k, (leader, follower, lag, share) in enumerate(
        [("LEAD", "FOLL", 3, 0.95), ("L2", "F2", 1, 0.85), ("L3", "F3", 2, 0.75), ("L4", "F4", 5, 0.65)]
    ):
        lead = gbm_returns(100 + k, LENGTH, vol=0.01)
        follow = gbm_returns(200 + k, LENGTH, vol=0.004)
        follow[lag:] += share * lead[:-lag]
        series[leader], series[follower] = lead, follow
    common = gbm_returns(400, LENGTH, vol=0.01)
    series["POS1"], series["POS2"] = common, 0.8 * common + gbm_returns(401, LENGTH, vol=0.006)
    series["INV1"] = gbm_returns(402, LENGTH, vol=0.01)
    series["INV2"] = -0.95 * series["INV1"] + gbm_returns(403, LENGTH, vol=0.003)
    twin = gbm_returns(404, LENGTH, vol=0.01)
    series["TWIN1"], series["TWIN2"] = twin, 0.98 * twin + gbm_returns(405, LENGTH, vol=0.002)
    for k in range(11):
        series[f"N{k}"] = gbm_returns(300 + k, LENGTH, vol=0.01)
    series["SPY"] = gbm_returns(900, LENGTH, vol=0.008)
    series["BIL"] = np.full(LENGTH, 0.0001)
    return series


def _history(series, joined=None, columns=None, start=START) -> history.History:
    """A frozen history of `series`: every stock a member since 2000 unless
    `joined` says otherwise. The member table is in reverse-alphabetical
    order, its own order as the S&P 500 table is, not the price columns'."""
    closes = make_closes(series, start=start)
    if columns is not None:  # the same prices, another column order
        closes = closes[columns]
    members = pd.DataFrame(
        {
            "security": "",
            "sector": "Test",
            "joined": pd.Series(
                {t: pd.Timestamp((joined or {}).get(t, "2000-01-01")) for t in sorted(closes.columns, reverse=True) if t not in REFERENCES},
                dtype="datetime64[ns]",
            ),
        }
    )
    members.index.name = "ticker"
    return history.History(open=closes.copy(), close=closes, members=members, frozen_on="test", path=Path("none"))


def test_fast_scan_equals_the_scan_on_a_window():
    closes = make_closes(_market(), start=START)
    window = closes.drop(columns=list(REFERENCES)).pct_change().iloc[1:].tail(formation.LOOKBACK)

    mine, theirs = formation.fast_scan(window), lagged._scan(window, 5, 60)

    for field in ("lag_pearson", "lag_rank", "same_day_pearson", "same_day_rank"):
        np.testing.assert_allclose(getattr(mine, field), getattr(theirs, field), atol=1e-12, equal_nan=True)


def test_the_strongest_delayed_pairs_are_the_scan_s():
    source = _history(_market())
    book = list(formation.books(source))[-1]
    assert list(book.returns.index[-1:]) == [book.formed_on] and len(book.returns) == formation.LOOKBACK

    chosen = formation.select(book, "delayed", 4)
    closes = source.close.loc[:book.formed_on].drop(columns=list(REFERENCES))
    expected = lagged.select_pairs(lagged.rank_lagged_pairs(closes, min_periods=60).pairs, min_abs_corr=0.0).head(4)

    assert set(zip(chosen["first"], chosen["second"], chosen["lag"])) == PLANTED
    assert list(zip(expected["leader"], expected["follower"], expected["lag_days"])) == list(
        zip(chosen["first"], chosen["second"], chosen["lag"])
    )
    assert chosen["strength"].tolist() == pytest.approx(expected["strength"].tolist())
    assert chosen["correlation"].tolist() == pytest.approx(expected["corr_lag"].tolist())
    strong = formation.select(book, "delayed", 50, min_abs_corr=0.8)
    assert set(zip(strong["first"], strong["second"], strong["lag"])) == PLANTED


def test_universe_rules():
    days = pd.bdate_range("2025-06-02", periods=126)

    def returns(seed: int, zeros: float = 0.0) -> np.ndarray:
        values = np.random.default_rng(seed).normal(0.0, 0.01, len(days))
        values[: int(len(days) * zeros)] = 0.0
        return values

    window = pd.DataFrame(
        {
            "STALE": returns(5, zeros=0.4),
            "QUIET": returns(6, zeros=0.1),
            "GAP": returns(4),
            "JOINED_AFTER": returns(3),
            "JOINED_INSIDE": returns(2),
            "OLD": returns(1),
        },  # the member table's order
        index=days,
    )
    window.loc[days[10], "GAP"] = np.nan
    joined = pd.Series(
        {
            "OLD": pd.Timestamp("2000-01-01"),
            "JOINED_INSIDE": days[5],
            "JOINED_AFTER": days[-1],
            "GAP": pd.Timestamp("2000-01-01"),
            "STALE": pd.Timestamp("2000-01-01"),
            "QUIET": pd.Timestamp("2000-01-01"),
            "NOT_A_MEMBER": pd.Timestamp("2000-01-01"),
        }
    )

    assert list(window.columns[formation.universe(window, joined)]) == ["QUIET", "OLD"]


def test_a_reused_ticker_is_not_traded_before_its_company_joined():
    # As SW, FERG and AMCR in Yahoo's history: another security's flat prices
    # first, the company's own only once it has joined the index.
    series = {f"N{k}": gbm_returns(300 + k, LENGTH, vol=0.01) for k in range(11)}
    own = gbm_returns(21, LENGTH, vol=0.01)
    own[:150] = 0.0
    series["SW"] = own
    series["SPY"] = gbm_returns(900, LENGTH, vol=0.008)
    series["BIL"] = np.full(LENGTH, 0.0001)
    joined_on = pd.bdate_range(START, periods=LENGTH + 1)[151]
    source = _history(series, {"SW": joined_on})

    made = list(formation.books(source))

    with_it = [book for book in made if "SW" in book.tickers]
    without = [book for book in made if "SW" not in book.tickers]
    assert without and with_it
    for book in made:
        assert ("SW" in book.tickers) == (book.returns.index[0] > joined_on)
    assert all((book.returns["SW"] != 0).all() for book in with_it)
    assert len(with_it[0].tickers) == 12 and len(without[0].tickers) == 11


def test_books_do_not_depend_on_the_order_of_the_price_columns():
    series = _market()
    # Half the stocks join during the data, so which stocks a book may trade changes from month to month.
    joined = {t: "2024-06-03" for t in list(series)[1::2]}
    order = list(series)
    straight = _history(series, joined, order)
    shuffled = _history(series, joined, order[::-1])
    assert straight.members.index.tolist() != straight.close.columns.drop(list(REFERENCES)).tolist()
    assert shuffled.members.index.tolist() != shuffled.close.columns.drop(list(REFERENCES)).tolist()

    a, b = list(formation.books(straight)), list(formation.books(shuffled))

    assert len(a) >= 4 and [x.formed_on for x in b] == [x.formed_on for x in a]
    late_joiners = [t for t in list(series)[1::2] if t not in REFERENCES]
    assert not set(late_joiners) & set(a[0].tickers) and set(late_joiners) <= set(a[-1].tickers)
    for x, y in zip(a, b):
        assert sorted(x.tickers) == sorted(y.tickers)
        pd.testing.assert_frame_equal(y.returns[x.tickers], x.returns)
        for mode in formation.MODES:
            left, right = formation.select(x, mode, 5), formation.select(y, mode, 5)
            assert list(zip(left["first"], left["second"], left["lag"])) == list(zip(right["first"], right["second"], right["lag"]))
            assert left["strength"].tolist() == pytest.approx(right["strength"].tolist(), abs=1e-12)


def test_each_book_is_formed_on_its_month_end_and_trades_the_whole_month_after():
    made = list(formation.books(_history(_market())))
    days = pd.bdate_range(START, periods=LENGTH + 1)

    assert len(made) >= 4
    for book in made:
        month = book.formed_on.to_period("M") + 1
        assert book.formed_on == days[days.to_period("M") == book.formed_on.to_period("M")][-1]
        assert book.traded.equals(pd.bdate_range(month.start_time, month.end_time))
    for earlier, later in zip(made, made[1:]):
        assert earlier.traded[-1] == later.formed_on
    assert made[-1].traded[-1] == days[days.to_period("M") == days[-1].to_period("M") - 1][-1]

    limited = list(formation.books(_history(_market()), first="2024-09", last="2024-10"))
    assert [f"{book.formed_on:%Y-%m-%d}" for book in limited] == ["2024-09-30", "2024-10-31"]
    assert f"{limited[-1].traded[-1]:%Y-%m-%d}" == "2024-11-29"


def test_by_default_the_books_are_the_protocol_s():
    late = {f"N{k}": gbm_returns(300 + k, LENGTH, vol=0.01) for k in range(12)}
    late["SPY"], late["BIL"] = gbm_returns(900, LENGTH, vol=0.008), np.full(LENGTH, 0.0001)
    early = {t: values[:220] for t, values in late.items()}

    def months(source, **bounds):
        return [f"{book.formed_on:%Y-%m}" for book in formation.books(source, **bounds)]

    assert (formation.FIRST_BOOK, formation.LAST_BOOK) == ("2009-12", "2026-10")
    assert months(_history(early, start="2009-06-01")) == ["2009-12", "2010-01", "2010-02"]
    assert months(_history(early, start="2009-06-01"), first=None) == ["2009-11", "2009-12", "2010-01", "2010-02"]
    through_october = ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10"]  # June has the 126th return behind it
    assert months(_history(late, start="2026-01-02")) == through_october
    assert months(_history(late, start="2026-01-02"), last=None) == [
        *through_october, "2026-11", "2026-12", "2027-01", "2027-02"
    ]


def test_month_ends_leave_out_the_months_that_cannot_be_traded_in_whole():
    to_early_december = pd.bdate_range("2026-01-02", "2026-12-03")
    to_new_year = pd.bdate_range("2026-01-02", "2026-12-31")

    assert [f"{day:%Y-%m}" for day in formation.month_ends(to_early_december)] == [f"2026-{m:02d}" for m in range(1, 11)]
    assert formation.month_ends(to_new_year)[-1] == pd.Timestamp("2026-11-30")
    asked = formation.month_ends(to_early_december, first="2026-03", last="2026-05")
    assert [f"{day:%Y-%m-%d}" for day in asked] == ["2026-03-31", "2026-04-30", "2026-05-29"]


def test_inverse_and_pairs_modes_rank_by_the_signed_same_day_correlation():
    book = list(formation.books(_history(_market())))[-1]

    inverse = formation.select(book, "inverse", 1)
    positive = formation.select(book, "pairs", 50)

    assert set(zip(inverse["first"], inverse["second"])) == {("INV1", "INV2")} and (inverse["correlation"] < -0.9).all()
    assert set(zip(positive["first"][:1], positive["second"][:1])) == {("POS1", "POS2")}
    assert 0.7 < positive["correlation"].iloc[0] < formation.SAME_ISSUER
    assert {"TWIN1", "TWIN2"} not in [{a, b} for a, b in zip(positive["first"], positive["second"])]  # two lines of one company


def test_a_delayed_pair_must_not_lose_to_its_same_day_link():
    # A and B: a lagged correlation of 0.6 under a same-day one of 0.9. C and D: 0.4 with none.
    lag_pearson = np.full((5, 4, 4), np.nan)
    lag_rank = np.full((5, 4, 4), np.nan)
    same = np.full((4, 4), np.nan)
    for leader, follower, lagged_ in ((0, 1, 0.6), (2, 3, 0.4)):
        lag_pearson[0, leader, follower] = lag_rank[0, leader, follower] = lagged_
        lag_pearson[0, follower, leader] = lag_rank[0, follower, leader] = 0.0  # the other direction, as computable as the scan always finds it
        same[leader, follower] = same[follower, leader] = 0.9 if leader == 0 else 0.1
    np.fill_diagonal(same, 1.0)
    book = formation.Book(  # only the tickers and the matrices matter to a selection
        formed_on=None,
        traded=None,
        tickers=["A", "B", "C", "D"],
        returns=None,
        scan=lagged._Scan(lag_pearson, lag_rank, same, same),
        vol=None,
        beta=None,
        beta_universe=None,
    )

    chosen = formation.select(book, "delayed", 5)

    assert list(zip(chosen["first"], chosen["second"], chosen["lag"])) == [("C", "D", 1)]

def test_selection_takes_each_stock_once_in_rank_order():
    book = list(formation.books(_history(_market())))[-1]

    for mode in formation.MODES:
        chosen = formation.select(book, mode, 8)
        stocks = list(chosen["first"]) + list(chosen["second"])
        assert len(set(stocks)) == 16 and list(chosen["rank"]) == list(range(1, 9))

    correlation = pd.DataFrame(book.scan.same_day_pearson, index=book.tickers, columns=book.tickers)
    for mode, sign in (("inverse", 1), ("pairs", -1)):
        chosen = formation.select(book, mode, 8)
        assert (sign * chosen["correlation"]).is_monotonic_increasing
        unused = [t for t in book.tickers if t not in set(chosen["first"]) | set(chosen["second"])]
        left = correlation.loc[unused, unused].to_numpy()
        left = left[np.triu_indices(len(unused), 1)]
        if mode == "pairs":  # pairs above 0.9 are never candidates
            left = left[left <= formation.SAME_ISSUER]
        assert (sign * left >= sign * chosen["correlation"].iloc[-1] - 1e-12).all()
    assert formation.select(book, "delayed", 4)["strength"].is_monotonic_decreasing


def test_a_book_carries_the_vols_and_betas_of_its_window():
    # SPY is the only common factor; each stock loads on it by a known amount.
    factor = gbm_returns(900, LENGTH, vol=0.008)
    loadings = [0.5, 0.75, 1.0, 1.25, 1.5] * 3
    series = {"SPY": factor, "BIL": np.full(LENGTH, 0.0001)}
    for k, loading in enumerate(loadings):
        series[f"B{k}"] = loading * factor + gbm_returns(600 + k, LENGTH, vol=0.004)
    book = list(formation.books(_history(series)))[-1]
    loadings = np.array(loadings)

    np.testing.assert_allclose(book.vol, book.returns.std(ddof=1).to_numpy())
    assert book.beta == pytest.approx(loadings, abs=0.15)
    # to the equal-weight universe, which carries the average loading of the factor
    assert book.beta_universe == pytest.approx(loadings / loadings.mean(), abs=0.2)
