"""The baselines: how a random book and a sector-matched book pick their
pairs, that both run through the engine a headline book does, and the band a
headline book is judged against."""

import numpy as np
import pandas as pd
import pytest

from inverted_finder import backtest, baselines, formation, history, runner, strategies
from test_pairs_rule import _swing_market
from test_strategies import _market, _source

MARKETS = {"delayed": _market(length=600), "inverse": _market(length=600), "pairs": _swing_market(length=600, noise=11)}
SECTORS = pd.Series(
    {
        "A": "Tech", "B": "Health", "C": "Tech", "D": "Health", "E": "Tech",
        "F": "Energy", "G": "Health", "H": "Tech", "I": "Energy", "J": "Energy",
    }
)
RANKED = pd.DataFrame(
    {
        "first": ["A", "B", "A", "C", "C", "C", "E", "E", "A", "H", "I", "F", "A"],
        "second": ["B", "A", "D", "B", "D", "G", "B", "G", "F", "D", "J", "I", "C"],
        "lag": list(range(1, 14)),
        "strength": np.arange(13) / 10.0,
        "correlation": -np.arange(13) / 10.0,
        "rank_strength": np.arange(13) / 20.0,
    }
)
THREE = {"LEAD": "a", "FOLL": "a", "L2": "a", "F2": "a", "L3": "a", "F3": "a", "NLEAD": "b", "NFOLL": "b"}
_LIBRARIES: dict = {}


def _chosen(strategy: str, sectors: dict | None = None):
    """The strategy's synthetic market and its library, formed once. With
    `sectors`, the planted stocks belong to two sectors instead of one, so
    that a sector-matched book can run short of pairs."""
    key = (strategy, sectors is not None)
    if key not in _LIBRARIES:
        source = _source(MARKETS[strategy])
        if sectors is not None:
            members = source.members.assign(sector=pd.Series(sectors).reindex(source.members.index).fillna("Test"))
            source = history.History(
                open=source.open, close=source.close, members=members, frozen_on="test", path=source.path
            )
        _LIBRARIES[key] = source, runner.library(source, first=None, last=None)
    return _LIBRARIES[key]


def test_a_random_book_takes_pairs_in_a_random_order_each_stock_once():
    picked = baselines.random_pairs(RANKED, 3, [1, 2, 3])

    assert picked["rank"].tolist() == [1, 2, 3] and list(picked.columns) == strategies.PAIR_COLUMNS
    stocks = [*picked["first"], *picked["second"]]
    assert len(set(stocks)) == 6  # a stock in at most one pair
    for pair in picked.itertuples(index=False):  # each pair keeps what the formation found for it
        found = RANKED[(RANKED["first"] == pair.first) & (RANKED["second"] == pair.second)].iloc[0]
        assert (pair.lag, pair.correlation, pair.strength) == (found.lag, found.correlation, found.strength)
    assert baselines.random_pairs(RANKED, 3, [1, 2, 3]).equals(picked)  # the same seed: the same book
    firsts = {tuple(baselines.random_pairs(RANKED, 3, [0, seed])["first"]) for seed in range(12)}
    assert len(firsts) > 1  # other seeds: other books
    month_free = baselines.draw_pairs(RANKED, 3, 5, 0, "random")
    assert month_free["rank"].tolist() == [1, 2, 3]
    assert not baselines.draw_pairs(RANKED, 3, 5, 1, "random").equals(month_free)  # the month is in the seed too
    assert not baselines.draw_pairs(RANKED, 3, 6, 0, "random").equals(month_free)  # and so is the draw's number
    whole = baselines.random_pairs(RANKED, 25, [4])  # it stops when the stocks are used up
    stocks = [*whole["first"], *whole["second"]]
    assert 0 < len(whole) <= 5 and len(set(stocks)) == 2 * len(whole)
    assert baselines.random_pairs(RANKED.iloc[:0], 3, [1]).empty


def test_a_sector_matched_book_replaces_each_pair_with_one_of_the_same_two_sectors():
    codes, numbers = baselines.sector_codes(RANKED, SECTORS)
    assert codes[0] == codes[1] and codes[10] == codes[11]  # "Tech and Health" is "Health and Tech"
    assert codes[0] != codes[8] and codes[0] != codes[12]  # neither "Tech and Energy" nor "Tech and Tech"
    selected = RANKED.iloc[[0, 1, 2]]
    wanted = baselines.sector_codes(selected, SECTORS, numbers)[0]

    book = baselines.matched_pairs(RANKED, selected, codes, wanted, [9])

    assert len(book) == 3 and book["rank"].tolist() == [1, 2, 3]
    placed = set()
    for pair in book.itertuples(index=False):
        assert {SECTORS[pair.first], SECTORS[pair.second]} == {"Tech", "Health"}
        assert pair.first not in placed and pair.second not in placed  # its stocks in no pair already placed
        placed |= {pair.first, pair.second}
    assert baselines.matched_pairs(RANKED, selected, codes, wanted, [9]).equals(book)
    six = RANKED.iloc[:6]  # six selected pairs of the same two sectors: three is the most that fit; the rest are left out
    wanted = baselines.sector_codes(six, SECTORS, numbers)[0]
    assert len(baselines.matched_pairs(RANKED, six, codes, wanted, [2])) == 3


def test_a_stock_whose_sector_is_not_known_is_a_sector_of_its_own():
    sectors = SECTORS.reindex([*SECTORS.index, "K"])  # K is a member whose sector is not known
    ranked = pd.concat([RANKED, RANKED.iloc[[0, 9]].assign(second="K", lag=[14, 15])], ignore_index=True)  # (A, K), (H, K)
    codes, numbers = baselines.sector_codes(ranked, sectors)
    assert codes[13] == codes[14]  # "Tech and the unknown sector" is one pair of sectors
    assert codes[13] != codes[0] and codes[13] != codes[12]  # neither "Tech and Health" nor "Tech and Tech"

    selected = ranked.iloc[[13]]  # (A, K) selected: only a pair of "Tech and the unknown sector" stands in for it
    wanted = baselines.sector_codes(selected, sectors, numbers)[0]

    book = baselines.matched_pairs(ranked, selected, codes, wanted, [7])
    assert len(book) == 1 and (book["first"].iloc[0], book["second"].iloc[0]) in {("A", "K"), ("H", "K")}


def test_a_book_is_judged_on_its_lower_sharpe_and_a_band_on_its_98_3rd_percentile():
    draws = pd.DataFrame({"draw": [0, 1, 2, 3], "spy": [1.0, -2.0, 0.5, np.nan], "universe": [0.5, -1.0, 0.7, 0.2]})

    np.testing.assert_allclose(baselines.statistic(draws), [0.5, -2.0, 0.5, np.nan])  # the lower of the two; a book without one, none
    assert baselines.band_limit(np.arange(2000.0) / 10.0) == pytest.approx((2000 - 1) * 0.983 / 10.0)  # between two draws
    assert baselines.band_limit(np.append(np.arange(4.0), np.nan), 0.5) == 1.5  # a book without a Sharpe is no draw


def test_both_bands_run_through_the_engine_a_headline_book_does():
    for strategy in strategies.STRATEGIES:
        source, chosen = _chosen(strategy, THREE if strategy == "delayed" else None)  # two sectors for the delayed strategy
        for band in baselines.BANDS:
            picks = []
            for month, book in enumerate(formation.books(source, None, None)):
                ranked = formation.ranked(book, strategy)
                if band == "sector":
                    selected = formation.select(book, strategy, 25)
                    codes, numbers = baselines.sector_codes(ranked, source.members["sector"])
                    wanted = baselines.sector_codes(selected, source.members["sector"], numbers)[0]
                    picks.append(baselines.draw_pairs(ranked, 25, 5, month, band, codes, wanted, selected))
                else:
                    picks.append(baselines.draw_pairs(ranked, 25, 5, month, band))
            ordinary = runner.run(chosen, strategy, picks=picks, hedges=baselines.HEDGES)

            mine = baselines.run_draws(source, strategy, band, [5], first=None, last=None)

            for hedge in baselines.HEDGES:
                expected = backtest.measures(ordinary.daily[hedge])
                assert mine[hedge].iloc[0] == pytest.approx(expected["sharpe"], abs=1e-12, nan_ok=True), (strategy, band, hedge)
                assert mine[f"{hedge}_turnover"].iloc[0] == pytest.approx(expected["turnover_year"], abs=1e-12)
            assert mine["pairs"].iloc[0] == sum(len(pairs) for pairs in picks)
            left_out = sum(
                len(formation.select(book, strategy, 25)) - len(pairs) for book, pairs in zip(chosen.books, picks)
            )
            assert mine["left_out"].iloc[0] == (left_out if band == "sector" else 0)
            if strategy == "delayed" and band == "sector":
                assert mine["left_out"].iloc[0] > 0  # its two sectors among the planted stocks: pairs without a match


def test_a_band_covers_each_draw_once_in_this_process():
    source = _source(_market(length=330, noise=3))

    for workers in (1, None):
        one = baselines.band(source, "delayed", "random", draws=5, workers=workers, chunk=2, first=None, last=None)

        assert one["draw"].tolist() == list(range(5)) and one["pairs"].gt(0).all()
        pd.testing.assert_frame_equal(one.drop(columns="draw"), baselines.run_draws(source, "delayed", "random", range(5), first=None, last=None).drop(columns="draw"))


def test_a_band_over_two_workers_is_the_band_over_one(frozen):
    source = history.load_history(history.latest_history(frozen))

    one = baselines.band(source, "delayed", "random", draws=4, workers=1, chunk=2, first=None, last=None)
    two = baselines.band(source, "delayed", "random", draws=4, workers=2, chunk=2, first=None, last=None)

    assert one["draw"].tolist() == [0, 1, 2, 3] and one["pairs"].gt(0).all()
    pd.testing.assert_frame_equal(one, two)
