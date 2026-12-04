import threading

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from helpers import gbm_returns, make_closes
from inverted_finder import lagged

L = 60  # lookback used across these tests
K = 5  # maximum lag
N = 2 * L + 30  # returns per ticker: enough for a full prior and ranking window


def _follows(leader: np.ndarray, delay: int, seed: int = 8) -> np.ndarray:
    """Returns that track `leader` from `delay` days earlier (correlation ~0.9)."""
    out = gbm_returns(seed, len(leader), vol=0.0044)
    out[delay:] += 0.9 * leader[:-delay]
    return out


def _lead_lag_returns() -> dict:
    leader = gbm_returns(1, N, vol=0.01)
    series = {"LEAD": leader, "FOLL": _follows(leader, 3)}
    series.update({f"T{k}": gbm_returns(50 + k, N) for k in range(3)})
    return series


def _outlier_pair() -> tuple[np.ndarray, np.ndarray]:
    """A moderate delayed link (rank correlation ~0.4) that one huge aligned
    jump in the ranking window inflates to ~0.9 for Pearson only."""
    x = gbm_returns(7, N, vol=0.01)
    y = gbm_returns(8, N, vol=0.0094)
    y[3:] += 0.2 * x[:-3]
    x[120] += 0.20
    y[123] += 0.20
    return x, y


def _row(pairs: pd.DataFrame, leader: str, follower: str):
    hit = pairs[(pairs["leader"] == leader) & (pairs["follower"] == follower)]
    assert len(hit) == 1, f"pair {leader}->{follower} not found exactly once"
    return hit.iloc[0]


def _unordered_row(pairs: pd.DataFrame, a: str, b: str):
    hit = pairs[((pairs["leader"] == a) & (pairs["follower"] == b)) | ((pairs["leader"] == b) & (pairs["follower"] == a))]
    assert len(hit) == 1, f"pair {a}/{b} not found exactly once"
    return hit.iloc[0]


def _ranking(series: dict, **kwargs):
    kwargs.setdefault("lookback", L)
    kwargs.setdefault("max_lag", K)
    kwargs.setdefault("min_periods", 30)
    return lagged.rank_lagged_pairs(make_closes(series), **kwargs)


def _chosen(pairs: pd.DataFrame, **kwargs) -> set[str]:
    selected = lagged.select_pairs(pairs, **kwargs)
    return {f"{a}->{b}" for a, b in zip(selected["leader"], selected["follower"])}


# --- known answer -----------------------------------------------------------

def test_planted_leader_and_follower_ranks_first_with_the_right_lag():
    ranking = _ranking(_lead_lag_returns())
    selected = lagged.select_pairs(ranking.pairs, min_abs_corr=0.3)

    assert selected.iloc[0]["rank"] == 1
    assert (selected.iloc[0]["leader"], selected.iloc[0]["follower"]) == ("LEAD", "FOLL")
    row = _row(ranking.pairs, "LEAD", "FOLL")
    assert row["lag_days"] == 3
    assert row["corr_lag"] > 0.8
    assert row["corr_lag_rank"] > 0.8
    assert abs(row["corr_same_day"]) < 0.15
    assert abs(row["corr_reverse"]) < 0.15


def test_direction_is_not_confused_with_its_reverse():
    pairs = _ranking(_lead_lag_returns()).pairs

    assert ((pairs["leader"] == "FOLL") & (pairs["follower"] == "LEAD")).sum() == 0
    assert ((pairs["leader"] == "LEAD") & (pairs["follower"] == "FOLL")).sum() == 1


def test_negative_delayed_relationship_is_found():
    leader = gbm_returns(1, N, vol=0.01)
    row = _row(_ranking({"UP": leader, "DOWN": _follows(-leader, 1), "X": gbm_returns(9, N)}).pairs, "UP", "DOWN")

    assert row["lag_days"] == 1
    assert row["corr_lag"] < -0.8
    assert row["strength"] > 0.8


def test_lag_is_searched_up_to_the_maximum():
    leader = gbm_returns(1, N, vol=0.01)
    series = {"A": leader, "B": _follows(leader, K)}
    series.update({f"T{k}": gbm_returns(60 + k, N) for k in range(2)})

    row = _row(_ranking(series).pairs, "A", "B")

    assert row["lag_days"] == K
    assert row["n"] == L - K


# --- robustness: a few extreme days must not look like a relationship -------

def test_outlier_inflated_pair_ranks_below_a_robust_one():
    x, y = _outlier_pair()
    leader = gbm_returns(1, N, vol=0.01)
    series = {"JUMPX": x, "JUMPY": y, "LEAD": leader, "FOLL": _follows(leader, 3)}
    pairs = _ranking(series).pairs

    outlier = _row(pairs, "JUMPX", "JUMPY")
    robust = _row(pairs, "LEAD", "FOLL")
    assert outlier["lag_days"] == 3
    assert outlier["corr_lag"] > 0.7  # Pearson is fooled by the one aligned jump
    assert 0.2 < outlier["corr_lag_rank"] < 0.45  # ranks see the moderate link only
    assert robust["strength"] > 0.8
    assert 0.2 < outlier["strength"] < 0.45
    assert pairs.index[pairs["leader"] == "LEAD"][0] < pairs.index[pairs["leader"] == "JUMPX"][0]


def test_strength_is_the_weaker_correlation_and_zero_on_a_sign_clash():
    strength = lagged.strength_of(
        np.array([0.9, -0.4, 0.3, np.nan, 0.5]),
        np.array([-0.5, -0.3, 0.6, 0.5, np.nan]),
    )

    assert strength[:3].tolist() == [0.0, pytest.approx(0.3), pytest.approx(0.3)]
    assert np.isnan(strength[3:]).all()


# --- persistence ------------------------------------------------------------

def test_stable_when_the_relationship_held_in_the_prior_window_too():
    row = _row(_ranking(_lead_lag_returns()).pairs, "LEAD", "FOLL")

    assert bool(row["stable"]) is True
    assert row["corr_lag_prior"] > 0.8


def test_no_relationship_in_the_prior_window_when_it_only_holds_now():
    leader = gbm_returns(1, N, vol=0.01)
    only_now = np.concatenate([gbm_returns(13, N - L), _follows(leader[N - L:], 3)])

    row = _row(_ranking({"LEAD": leader, "FOLL": only_now}).pairs, "LEAD", "FOLL")

    assert row["corr_lag"] > 0.8
    assert abs(row["corr_lag_prior"]) < 0.15
    # With no relationship before, the sign of the prior correlation is a coin
    # flip: `stable` alone must not be read as evidence. The magnitude is.


def test_not_stable_when_the_prior_window_shows_the_opposite_sign():
    leader = gbm_returns(1, N, vol=0.01)
    flipped = np.concatenate([-_follows(leader[: N - L], 3), _follows(leader[N - L:], 3)])

    row = _row(_ranking({"LEAD": leader, "FOLL": flipped}).pairs, "LEAD", "FOLL")

    assert row["corr_lag"] > 0.8
    assert row["corr_lag_prior"] < -0.8
    assert bool(row["stable"]) is False


def test_no_prior_window_means_not_stable():
    leader = gbm_returns(1, L, vol=0.01)
    ranking = lagged.rank_lagged_pairs(
        make_closes({"LEAD": leader, "FOLL": _follows(leader, 3)}), lookback=L, max_lag=K, min_periods=30
    )

    row = _row(ranking.pairs, "LEAD", "FOLL")
    assert np.isnan(row["corr_lag_prior"])
    assert bool(row["stable"]) is False
    assert ranking.prior_start is None


# --- counting and significance ---------------------------------------------

def test_every_pair_once_and_correlations_counted():
    ranking = _ranking(_lead_lag_returns())

    pairs = ranking.pairs
    assert len(pairs) == 10  # C(5, 2)
    assert ranking.retained == 5
    assert ranking.pairs_untested == 0
    assert pairs[["leader", "follower"]].apply(frozenset, axis=1).nunique() == 10
    assert ranking.correlations_tested == 5 * 4 * K
    assert ranking.sidak_alpha == pytest.approx(1.0 - 0.95 ** (1.0 / (5 * 4 * K)))
    assert (pairs["significant_sidak"] == (pairs["p_value"] < ranking.sidak_alpha)).all()


def test_p_value_comes_from_the_rank_correlation_and_matches_scipy():
    closes = make_closes(_lead_lag_returns())
    ranking = lagged.rank_lagged_pairs(closes, lookback=L, max_lag=K, min_periods=30)
    window = lagged.daily_returns(closes).iloc[1:].iloc[-L:]
    row = _row(ranking.pairs, "LEAD", "FOLL")

    reference = stats.spearmanr(window["LEAD"].iloc[:-3], window["FOLL"].iloc[3:])

    assert row["corr_lag"] > row["corr_lag_rank"] > 0.8  # both reported, Pearson and rank
    assert row["corr_lag_rank"] == pytest.approx(reference.statistic, abs=1e-12)
    assert row["p_value"] == pytest.approx(reference.pvalue, rel=1e-9)
    assert row["n"] == L - 3


def test_sign_flip_flags_a_pair_that_reverses_the_next_day():
    leader = gbm_returns(1, N, vol=0.01)
    lagged_leader = np.concatenate([[0.0], leader[:-1]])
    reversing = 0.5 * leader - 0.7 * lagged_leader + gbm_returns(14, N, vol=0.002)
    row = _row(_ranking({"A": leader, "REV": reversing}).pairs, "A", "REV")
    planted = _row(_ranking(_lead_lag_returns()).pairs, "LEAD", "FOLL")

    assert row["corr_same_day"] > 0.3 and row["corr_lag"] < -0.3
    assert bool(row["sign_flip"]) is True
    assert bool(planted["sign_flip"]) is False


# --- selection --------------------------------------------------------------

def test_edge_excludes_pairs_dominated_by_the_same_day_link():
    leader = gbm_returns(1, N, vol=0.01)
    noise = gbm_returns(13, N, vol=0.002)
    same_day = 0.6 * leader + 0.4 * np.concatenate([[0.0], leader[:-1]]) + noise
    delayed = 0.4 * leader + 0.6 * np.concatenate([[0.0], leader[:-1]]) + noise
    pairs = _ranking({"A": leader, "SAMEDAY": same_day, "DELAYED": delayed}).pairs

    strong_side = _row(pairs, "A", "SAMEDAY")
    lag_side = _row(pairs, "A", "DELAYED")
    assert abs(strong_side["corr_same_day"]) > abs(strong_side["corr_lag"]) > 0.3
    assert abs(lag_side["corr_lag"]) > abs(lag_side["corr_same_day"])

    kept = _chosen(pairs, min_abs_corr=0.3)
    assert "A->DELAYED" in kept
    assert "A->SAMEDAY" not in kept


def test_min_edge_is_a_margin_over_same_day_and_reverse():
    leader = gbm_returns(1, N, vol=0.01)
    noise = gbm_returns(13, N, vol=0.002)
    narrow = 0.5 * leader + 0.58 * np.concatenate([[0.0], leader[:-1]]) + noise
    wide = 0.2 * leader + 0.75 * np.concatenate([[0.0], leader[:-1]]) + noise
    pairs = _ranking({"A": leader, "NARROW": narrow, "WIDE": wide}).pairs

    at_zero = _chosen(pairs, min_abs_corr=0.3)
    at_two = _chosen(pairs, min_abs_corr=0.3, min_edge=0.2)

    assert "A->NARROW" in at_zero and "A->WIDE" in at_zero
    assert "A->NARROW" not in at_two
    assert "A->WIDE" in at_two


def test_min_prior_keeps_only_persistent_pairs():
    leader = gbm_returns(1, N, vol=0.01)
    only_now = np.concatenate([gbm_returns(11, N - L), _follows(leader[N - L:], 3, seed=12)])
    pairs = _ranking({"LEAD": leader, "FOLL": _follows(leader, 3), "NEW": only_now}).pairs

    chosen = lagged.select_pairs(pairs, min_abs_corr=0.3, min_prior=0.5)

    assert {f"{a}->{b}" for a, b in zip(chosen["leader"], chosen["follower"])} == {"LEAD->FOLL"}
    assert chosen["stable"].all()
    assert (chosen["corr_lag_prior"].abs() >= 0.5).all()


def test_top_numbers_the_first_pairs():
    selected = lagged.select_pairs(_ranking(_lead_lag_returns()).pairs, min_abs_corr=0.3, top=1)

    assert len(selected) == 1
    assert selected["rank"].tolist() == [1]
    assert list(selected.columns) == lagged.LAG_COLUMNS


def test_stable_only_drops_a_pair_whose_prior_window_disagrees():
    leader = gbm_returns(1, N, vol=0.01)
    flipped = np.concatenate([-_follows(leader[: N - L], 3), _follows(leader[N - L:], 3)])
    pairs = _ranking({"LEAD": leader, "FOLL": _follows(leader, 3), "FLIP": flipped}).pairs

    assert _chosen(pairs, min_abs_corr=0.3) == {"LEAD->FOLL", "LEAD->FLIP"}
    assert _chosen(pairs, min_abs_corr=0.3, stable_only=True) == {"LEAD->FOLL"}


def test_select_on_empty_ranking():
    selected = lagged.select_pairs(pd.DataFrame(columns=[c for c in lagged.LAG_COLUMNS if c != "rank"]))

    assert list(selected.columns) == lagged.LAG_COLUMNS
    assert selected.empty


# --- missing data and diagnostics -------------------------------------------

def test_short_history_ticker_gets_its_own_overlap():
    closes = make_closes(_lead_lag_returns())
    short = np.full(len(closes), np.nan)
    short[-41:] = 100.0 * np.cumprod(1.0 + np.concatenate([[0.0], gbm_returns(17, 40)]))
    closes["SHORT"] = short

    ranking = lagged.rank_lagged_pairs(closes, lookback=L, max_lag=K, min_periods=30)

    assert "SHORT" not in ranking.excluded
    full = _unordered_row(ranking.pairs, "LEAD", "T0")
    assert full["n"] == L - full["lag_days"]
    partial = _unordered_row(ranking.pairs, "SHORT", "T1")
    # The lag only shortens the overlap of the ticker that leads.
    expected = 40 - partial["lag_days"] if partial["leader"] == "SHORT" else 40
    assert partial["n"] == expected


def test_rank_correlation_is_exact_spearman_even_when_a_ticker_has_gaps():
    closes = make_closes(_lead_lag_returns())
    short = np.full(len(closes), np.nan)
    short[-41:] = 100.0 * np.cumprod(1.0 + np.concatenate([[0.0], gbm_returns(17, 40)]))
    closes["SHORT"] = short
    ranking = lagged.rank_lagged_pairs(closes, lookback=L, max_lag=K, min_periods=30)
    window = lagged.daily_returns(closes).iloc[1:].iloc[-L:]

    for other in ("LEAD", "T0", "T2"):
        row = _unordered_row(ranking.pairs, "SHORT", other)
        lag = row["lag_days"]
        lead = window[row["leader"]].iloc[:-lag].reset_index(drop=True)  # row i of the leader
        follow = window[row["follower"]].iloc[lag:].reset_index(drop=True)  # pairs with row i of the follower
        both = lead.notna() & follow.notna()

        reference = stats.spearmanr(lead[both], follow[both])
        assert row["n"] == int(both.sum())
        assert row["corr_lag_rank"] == pytest.approx(reference.statistic, abs=1e-12)
        assert row["p_value"] == pytest.approx(reference.pvalue, rel=1e-9)


def test_rank_correlation_stays_exact_when_every_ticker_misses_a_day():
    closes = make_closes(_lead_lag_returns())
    closes.iloc[-2] = np.nan  # Yahoo without one day's close for the whole market
    ranking = lagged.rank_lagged_pairs(closes, lookback=L, max_lag=K, min_periods=30)
    window = ranking.window

    for leader, follower in (("LEAD", "FOLL"), ("T0", "T1")):
        row = _unordered_row(ranking.pairs, leader, follower)
        lag = row["lag_days"]
        lead = window[row["leader"]].iloc[:-lag].reset_index(drop=True)
        follow = window[row["follower"]].iloc[lag:].reset_index(drop=True)
        both = lead.notna() & follow.notna()

        # One close set to NaN costs two returns, and the lag only shortens
        # the side of the ticker that leads... here every ticker loses both.
        assert row["n"] == int(both.sum()) == L - lag - 2
        reference = stats.spearmanr(lead[both], follow[both])
        assert row["corr_lag_rank"] == pytest.approx(reference.statistic, abs=1e-12)


def test_many_tickers_with_gaps_do_not_slow_the_chance_check():
    # 2026-12-03: Yahoo returned no close at all for that day, every ticker
    # became "gappy" at once and the re-timed copy scattered those gaps; the
    # rank correlations then took minutes for 500 tickers.
    length = 2 * 126 + 30
    series = {f"T{k:03d}": gbm_returns(700 + k, length) for k in range(80)}
    for name in ("S0", "S1", "S2"):  # a few short histories on top
        short = np.full(length + 1, np.nan)  # one price per return, plus the starting price
        short[-81:] = 100.0 * np.cumprod(1.0 + np.concatenate([[0.0], gbm_returns(710 + int(name[1]), 80)]))
        series[name] = short
    closes = make_closes({name: values for name, values in series.items() if name not in ("S0", "S1", "S2")})
    for name in ("S0", "S1", "S2"):
        closes[name] = series[name]
    closes.iloc[-1] = np.nan
    ranking = lagged.rank_lagged_pairs(closes)
    assert len(ranking.excluded) == 0 and ranking.retained == 83

    done, result = threading.Event(), {}

    def run():
        result["chance"] = lagged.chance_hits(ranking)
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert done.wait(20), "the chance check needed more than 20 seconds for 83 tickers"
    assert result["chance"] is not None


# --- chance check -----------------------------------------------------------

def _planted_among_noise() -> lagged.LagRanking:
    leader = gbm_returns(1, N, vol=0.01)
    series = {"LEAD": leader, "FOLL": _follows(leader, 3)}
    series.update({f"T{k:02d}": gbm_returns(200 + k, N) for k in range(10)})
    return _ranking(series)


def test_chance_check_counts_no_planted_relationship():
    ranking = _planted_among_noise()

    assert lagged.chance_hits(ranking, min_abs_corr=0.5) == 0.0
    assert _chosen(ranking.pairs, min_abs_corr=0.5) == {"LEAD->FOLL"}
    assert lagged.chance_hits(ranking, min_abs_corr=0.3) == lagged.chance_hits(ranking, min_abs_corr=0.3)


def test_chance_check_needs_ten_tickers():
    # With few tickers the market part of the copy is largely the pair's own returns.
    ranking = _ranking(_lead_lag_returns())  # 5 tickers

    assert lagged.chance_hits(ranking, min_abs_corr=0.3) is None


def test_chance_check_matches_the_real_count_on_unrelated_tickers():
    ranking = _ranking({f"T{k:02d}": gbm_returns(300 + k, N) for k in range(30)})

    real = len(lagged.select_pairs(ranking.pairs, min_abs_corr=0.3))
    chance = lagged.chance_hits(ranking, min_abs_corr=0.3)

    assert 0.6 * real <= chance <= 1.6 * real  # 63 real against 69 when this test was written


def test_chance_check_leaves_out_pairs_that_keep_a_shifted_same_day_link():
    # POS and NEG share a factor the same day that the market pulls apart, so
    # their robust same-day strength is low while their residual link is
    # strong. Rotated by offsets within the lag range, that link reappears as
    # a lagged one: an artifact of the copy, which must not be counted.
    rng = np.random.default_rng(5)
    market, shared = 0.01 * rng.standard_normal(N), 0.01 * rng.standard_normal(N)
    series = {f"T{k:02d}": market + gbm_returns(400 + k, N) for k in range(10)}
    series["POS"] = market + 1.5 * shared + gbm_returns(401, N)
    series["NEG"] = -market + 1.5 * shared + gbm_returns(402, N)
    ranking = _ranking(series)
    low, high = ranking.window.columns.get_loc("NEG"), ranking.window.columns.get_loc("POS")

    def artifact(seed):
        ok, uncollided, leader, follower = lagged._surrogate_hits(ranking, 0.3, 0.0, seed)
        the_pair = ((leader == low) & (follower == high)) | ((leader == high) & (follower == low))
        passed = ok[the_pair]
        return bool(passed[0] and not uncollided[the_pair][0]), ok, uncollided

    seed = next((s for s in range(60) if artifact(s)[0]), None)  # 1 when this test was written
    assert seed is not None, "the pair never kept a shifted copy of its same-day link"
    _, ok, uncollided = artifact(seed)
    assert ok.sum() > (ok & uncollided).sum()
    assert lagged.chance_hits(ranking, min_abs_corr=0.3, seed=seed) == pytest.approx(
        (ok & uncollided).sum() * len(ok) / uncollided.sum()
    )


def test_uncollided_pairs_stay_more_than_the_max_lag_apart():
    far = lagged._uncollided(np.array([10, 12, 80]), 126, 5)

    assert far.tolist() == [[False, False, True], [False, False, True], [True, True, False]]
    # 124 is three days before 1 once the window wraps around.
    assert lagged._uncollided(np.array([1, 124]), 126, 5).tolist() == [[False, False], [False, False]]


def test_prior_chance_is_one_tail_of_the_null():
    assert lagged.prior_chance(123, 0.0) == 0.5
    assert lagged.prior_chance(123, 0.2) == pytest.approx(0.0133, abs=0.0006)


def test_passes_needs_a_verifiable_edge():
    assert lagged.passes(np.array([0.5, 0.5]), np.array([0.1, np.nan]), np.array([0.1, 0.1]), 0.3, 0.0).tolist() == [True, False]
    assert lagged.passes(np.array([0.5, 0.35]), np.array([0.1, 0.1]), np.array([0.1, 0.1]), 0.4, 0.0).tolist() == [True, False]
    assert lagged.passes(np.array([0.5]), np.array([0.35]), np.array([0.1]), 0.3, 0.2).tolist() == [False]


def test_recent_returns_are_reported():
    closes = make_closes(_lead_lag_returns())

    row = _row(
        lagged.rank_lagged_pairs(closes, lookback=L, max_lag=K, min_periods=30, recent=5).pairs, "LEAD", "FOLL"
    )

    assert row["ret_leader_recent"] == pytest.approx(closes["LEAD"].iloc[-1] / closes["LEAD"].iloc[-6] - 1.0)


# --- validation -------------------------------------------------------------

def test_rejects_unusable_settings():
    closes = make_closes(_lead_lag_returns())
    with pytest.raises(ValueError, match="max_lag must be at least 1"):
        lagged.rank_lagged_pairs(closes, lookback=L, max_lag=0, min_periods=30)
    with pytest.raises(ValueError, match=r"max_lag \(40\) is too large"):
        lagged.rank_lagged_pairs(closes, lookback=L, max_lag=40, min_periods=30)

    pairs = _ranking(_lead_lag_returns()).pairs
    with pytest.raises(ValueError, match="min_abs_corr must be between 0 and 1"):
        lagged.select_pairs(pairs, min_abs_corr=1.5)
    with pytest.raises(ValueError, match="min_edge must be between 0 and 1"):
        lagged.select_pairs(pairs, min_edge=-0.1)
    with pytest.raises(ValueError, match="min_prior must be between 0 and 1"):
        lagged.select_pairs(pairs, min_prior=2.0)
    with pytest.raises(ValueError, match="top must be at least 1"):
        lagged.select_pairs(pairs, top=0)
    with pytest.raises(ValueError, match="min_edge must be between 0 and 1"):
        lagged.check_thresholds(0.3, 2.0, 0.0)  # the check the command line runs before downloading
