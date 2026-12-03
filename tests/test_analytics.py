import numpy as np
import pandas as pd
import pytest
from scipy import stats

from helpers import gbm_returns, make_closes
from inverted_finder import analytics

L = 60  # lookback used across these tests
N = 2 * L + 30  # returns per ticker: enough for a full prior and ranking window


def _independent(n_tickers: int = 6, seed0: int = 100) -> dict:
    return {f"T{k}": gbm_returns(seed0 + k, N) for k in range(n_tickers)}


def _row(pairs: pd.DataFrame, a: str, b: str):
    hit = pairs[(pairs["ticker_a"] == a) & (pairs["ticker_b"] == b)]
    assert len(hit) == 1, f"pair {a}/{b} not found exactly once"
    return hit.iloc[0]


def _ranking(series: dict, **kwargs):
    kwargs.setdefault("lookback", L)
    kwargs.setdefault("min_periods", 30)
    return analytics.rank_inverse_pairs(make_closes(series), **kwargs)


def _split_regime_tickers() -> dict:
    """A, B, C share one factor: B inverts it only in the ranking window,
    C inverts it in both windows."""
    lead = gbm_returns(9, N - 2 * L)
    a_prior, a_current = gbm_returns(1, L), gbm_returns(2, L)
    return {
        "A": np.concatenate([lead, a_prior, a_current]),
        "B": np.concatenate([lead, a_prior, -a_current]),
        "C": np.concatenate([lead, -a_prior, -a_current]),
    }


def test_every_pair_once_most_negative_first():
    ranking = _ranking(_independent(6))

    pairs = ranking.pairs
    assert len(pairs) == 15 == ranking.pairs_tested
    assert ranking.retained == 6
    assert ranking.excluded == []
    assert (pairs["ticker_a"] < pairs["ticker_b"]).all()
    assert pairs[["ticker_a", "ticker_b"]].apply(frozenset, axis=1).nunique() == 15
    assert pairs["corr"].is_monotonic_increasing
    assert (pairs["n"] == L).all()
    assert "rank" not in pairs.columns


def test_correlation_uses_only_the_last_lookback_returns():
    # A and B move together everywhere except in the ranking window.
    ranking = _ranking(_split_regime_tickers())

    row = _row(ranking.pairs, "A", "B")
    assert row["corr"] == pytest.approx(-1.0, abs=1e-9)
    assert row["corr_prior"] == pytest.approx(1.0, abs=1e-9)
    assert bool(row["stable"]) is False


def test_exact_negative_returns_rank_first():
    x = gbm_returns(1, N)
    series = {"AAA": x, "BBB": -x}
    series.update(_independent(5, seed0=200))
    ranking = _ranking(series)

    best = ranking.pairs.iloc[0]
    assert (best["ticker_a"], best["ticker_b"]) == ("AAA", "BBB")
    assert best["corr"] == pytest.approx(-1.0, abs=1e-6)
    assert best["corr_prior"] == pytest.approx(-1.0, abs=1e-6)
    assert bool(best["stable"]) is True
    assert best["p_value"] == 0.0
    assert bool(best["significant_sidak"]) is True


def test_stable_requires_inverse_in_the_prior_window():
    ranking = _ranking(_split_regime_tickers())

    inverse_now_only = _row(ranking.pairs, "A", "B")
    assert inverse_now_only["corr"] == pytest.approx(-1.0, abs=1e-9)
    assert inverse_now_only["corr_prior"] == pytest.approx(1.0, abs=1e-9)
    assert bool(inverse_now_only["stable"]) is False

    inverse_both = _row(ranking.pairs, "A", "C")
    assert inverse_both["corr"] == pytest.approx(-1.0, abs=1e-9)
    assert inverse_both["corr_prior"] == pytest.approx(-1.0, abs=1e-9)
    assert bool(inverse_both["stable"]) is True

    same_now = _row(ranking.pairs, "B", "C")
    assert same_now["corr"] == pytest.approx(1.0, abs=1e-9)
    assert bool(same_now["stable"]) is False


def test_half_columns_split_the_ranking_window():
    x = gbm_returns(1, N)
    ranking = _ranking({"A": x, "B": np.concatenate([x[:-L], -x[-L:]])})

    row = _row(ranking.pairs, "A", "B")
    assert row["corr_first_half"] == pytest.approx(-1.0, abs=1e-9)
    assert row["corr_second_half"] == pytest.approx(-1.0, abs=1e-9)
    assert row["corr_prior"] == pytest.approx(1.0, abs=1e-9)


def test_half_columns_detect_a_regime_change_inside_the_window():
    x = gbm_returns(1, N)
    # Inverse in the first half of the ranking window, in step in the second.
    b = np.concatenate([x[:-L], -x[-L:-L // 2], x[-L // 2 :]])
    ranking = _ranking({"A": x, "B": b})

    row = _row(ranking.pairs, "A", "B")
    assert row["corr_first_half"] == pytest.approx(-1.0, abs=1e-9)
    assert row["corr_second_half"] == pytest.approx(1.0, abs=1e-9)


def test_partial_history_ticker_does_not_shorten_other_pairs():
    closes = make_closes(_independent(4))
    ipo = np.full(len(closes), np.nan)
    ipo[-41:] = 100.0 * np.cumprod(1.0 + np.concatenate([[0.0], gbm_returns(7, 40)]))
    closes["IPO"] = ipo

    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30)

    assert ranking.excluded == []
    assert ranking.retained == 5
    full = _row(ranking.pairs, "T0", "T1")
    assert full["n"] == L
    assert not np.isnan(full["corr_prior"])
    partial = _row(ranking.pairs, "IPO", "T0")
    assert partial["n"] == 40
    assert np.isnan(partial["corr_prior"])
    assert bool(partial["stable"]) is False


def test_gap_in_the_middle_lowers_only_that_tickers_overlap():
    closes = make_closes(_independent(4))
    closes["GAP"] = closes["T0"] * 1.5
    closes.iloc[-50:-40, closes.columns.get_loc("GAP")] = np.nan

    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30)

    assert _row(ranking.pairs, "T1", "T2")["n"] == L
    assert _row(ranking.pairs, "T0", "T1")["n"] == L
    # 10 missing prices and the return right after them are NaN: no forward-fill.
    assert _row(ranking.pairs, "GAP", "T0")["n"] == L - 11


def test_daily_returns_do_not_forward_fill():
    closes = pd.DataFrame({"X": [100.0, 101.0, np.nan, 103.0, 104.0]})

    returns = analytics.daily_returns(closes)["X"].tolist()

    assert returns[1] == pytest.approx(0.01)
    assert np.isnan(returns[2])
    assert np.isnan(returns[3])
    assert returns[4] == pytest.approx(104.0 / 103.0 - 1.0)


def test_p_value_matches_scipy_pearsonr():
    x = gbm_returns(1, N)
    closes = make_closes({"A": x, "B": -x + 0.5 * gbm_returns(2, N), "C": gbm_returns(3, N)})
    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30)
    window = analytics.daily_returns(closes).iloc[-L:]

    for a, b in [("A", "B"), ("A", "C"), ("B", "C")]:
        reference = stats.pearsonr(window[a], window[b])
        row = _row(ranking.pairs, a, b)
        assert row["corr"] == pytest.approx(reference.statistic, abs=1e-12)
        assert row["p_value"] == pytest.approx(reference.pvalue, rel=1e-9)
        assert row["n"] == L
    assert _row(ranking.pairs, "A", "B")["corr"] < -0.8


def test_significant_flag_follows_sidak():
    x = gbm_returns(1, N)
    ranking = _ranking({"A": x, "B": -x + 0.5 * gbm_returns(2, N), "C": gbm_returns(3, N)})

    assert ranking.pairs_tested == 3
    assert ranking.sidak_alpha == pytest.approx(1.0 - 0.95 ** (1.0 / 3.0))
    expected = ranking.pairs["p_value"] < ranking.sidak_alpha
    assert (ranking.pairs["significant_sidak"] == expected).all()
    # A/B is near -0.94 over 60 returns: significant; A/C is noise: not.
    assert bool(_row(ranking.pairs, "A", "B")["significant_sidak"]) is True
    assert bool(_row(ranking.pairs, "A", "C")["significant_sidak"]) is False
    assert 0.0 < ranking.sidak_min_abs_corr < 1.0


def test_sidak_threshold_formula():
    assert analytics.sidak_threshold(0.05, 1) == pytest.approx(0.05)
    assert analytics.sidak_threshold(0.05, 125_000) == pytest.approx(4.1e-7, rel=0.02)


def test_perfect_correlation_gives_finite_statistics():
    t_stat, p_value = analytics.correlation_stats(
        np.array([-1.0, 1.0, 0.0]), np.array([60, 60, 60])
    )

    assert np.isfinite(t_stat).all()
    assert np.isfinite(p_value).all()
    assert (p_value[:2] == 0.0).all()
    assert t_stat[2] == 0.0
    assert p_value[2] == pytest.approx(1.0)


def test_ticker_below_min_periods_is_excluded():
    closes = make_closes(_independent(4))
    short = np.full(len(closes), np.nan)
    short[-21:] = 50.0 * np.cumprod(1.0 + np.concatenate([[0.0], gbm_returns(8, 20)]))
    closes["SHORT"] = short

    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30)

    assert ranking.excluded == ["SHORT"]
    assert ranking.retained == 4
    assert ranking.pairs_tested == 6
    assert not ranking.pairs[["ticker_a", "ticker_b"]].isin(["SHORT"]).any().any()


def test_recent_return_covers_the_last_n_closes():
    x = gbm_returns(1, N)
    closes = make_closes({"AAA": x, "BBB": -x})

    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30, recent=5)

    row = _row(ranking.pairs, "AAA", "BBB")
    expected = closes["AAA"].iloc[-1] / closes["AAA"].iloc[-6] - 1.0
    assert row["ret_a_recent"] == pytest.approx(expected, rel=1e-12)
    assert row["ret_b_recent"] == pytest.approx(
        closes["BBB"].iloc[-1] / closes["BBB"].iloc[-6] - 1.0, rel=1e-12
    )


def test_select_pairs_filters_then_ranks():
    x = gbm_returns(1, N)
    series = {"AAA": x, "BBB": -x}
    series.update(_independent(8, seed0=300))
    ranking = _ranking(series)

    every = analytics.select_pairs(ranking.pairs, min_abs_corr=None)
    assert len(every) == 45
    assert every["rank"].tolist() == list(range(1, 46))

    strong = analytics.select_pairs(ranking.pairs, min_abs_corr=0.3)
    assert ("AAA", "BBB") in set(zip(strong["ticker_a"], strong["ticker_b"]))
    assert (strong["corr"] <= -0.3).all()
    assert strong["rank"].tolist() == list(range(1, len(strong) + 1))

    top = analytics.select_pairs(ranking.pairs, top=3)
    assert len(top) == 3
    assert top["rank"].tolist() == [1, 2, 3]
    assert top["corr"].tolist() == ranking.pairs["corr"].head(3).tolist()

    stable = analytics.select_pairs(ranking.pairs, min_abs_corr=None, stable_only=True)
    assert stable["stable"].all()
    assert len(stable) == int(ranking.pairs["stable"].sum())

    non_positive = analytics.select_pairs(ranking.pairs)
    assert len(non_positive) == int((ranking.pairs["corr"] <= 0).sum())
    assert (non_positive["corr"] <= 0).all()


def test_select_pairs_on_empty_ranking():
    empty = pd.DataFrame(columns=[c for c in analytics.REPORT_COLUMNS if c != "rank"])

    selected = analytics.select_pairs(empty)

    assert list(selected.columns) == analytics.REPORT_COLUMNS
    assert selected.empty


def test_empty_prior_window_leaves_corr_prior_nan():
    x = gbm_returns(1, L)
    ranking = analytics.rank_inverse_pairs(
        make_closes({"A": x, "B": -x, "C": gbm_returns(2, L)}), lookback=L, min_periods=30
    )

    row = _row(ranking.pairs, "A", "B")
    assert row["corr"] == pytest.approx(-1.0, abs=1e-6)
    assert np.isnan(row["corr_prior"])
    assert bool(row["stable"]) is False


def test_median_corr_is_reported():
    ranking = _ranking(_independent(20))

    assert ranking.pairs_tested == 190
    assert abs(ranking.median_corr) < 0.2


def test_window_dates_bound_the_ranking_window():
    closes = make_closes(_independent(3))

    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30)

    assert ranking.window_start == closes.index[-L]
    assert ranking.window_end == closes.index[-1]


def test_pairs_with_too_little_overlap_are_counted_not_tested():
    closes = make_closes(_independent(1))
    early = closes["T0"].to_numpy() * 1.1
    early[-(L - 35):] = np.nan  # valid for the first 35 rows of the window
    late = np.full(len(closes), np.nan)
    late[-(L - 30 + 1):] = 100.0 * np.cumprod(1.0 + np.concatenate([[0.0], gbm_returns(5, L - 30)]))
    closes["EARLY"], closes["LATE"] = early, late

    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30)

    assert ranking.retained == 3
    assert ranking.pairs_tested == 2
    assert ranking.pairs_untested == 1  # EARLY/LATE overlap on 5 rows only
    seen = {frozenset(pair) for pair in zip(ranking.pairs["ticker_a"], ranking.pairs["ticker_b"])}
    assert seen == {frozenset(("EARLY", "T0")), frozenset(("LATE", "T0"))}


def test_prior_window_bounds_are_reported():
    closes = make_closes(_independent(3))
    returns = analytics.daily_returns(closes).iloc[1:]

    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30)

    assert ranking.window_returns == L
    assert ranking.window_start == returns.index[-L]
    assert ranking.prior_returns == L
    assert ranking.prior_start == returns.index[-2 * L]
    assert ranking.prior_end == returns.index[-L - 1]

    ten_more = make_closes({"A": gbm_returns(1, L + 10), "B": gbm_returns(2, L + 10)})
    short = analytics.rank_inverse_pairs(ten_more, lookback=L, min_periods=30)
    assert short.prior_returns == 10
    assert short.prior_start is not None

    exact = make_closes({"A": gbm_returns(1, L), "B": gbm_returns(2, L)})
    none = analytics.rank_inverse_pairs(exact, lookback=L, min_periods=30)
    assert none.prior_returns == 0
    assert none.prior_start is None
    assert none.prior_end is None


def test_missing_latest_rows_affect_only_that_ticker():
    closes = make_closes({"A": gbm_returns(1, N), "B": gbm_returns(2, N), "C": gbm_returns(3, N)})
    closes.iloc[-3:, closes.columns.get_loc("B")] = np.nan

    ranking = analytics.rank_inverse_pairs(closes, lookback=L, min_periods=30, recent=5)

    full = _row(ranking.pairs, "A", "C")
    assert full["n"] == L
    assert not np.isnan(full["ret_a_recent"])
    assert not np.isnan(full["ret_b_recent"])
    halted = _row(ranking.pairs, "A", "B")
    assert halted["n"] == L - 3  # the 3 missing prices, nothing before them
    assert not np.isnan(halted["ret_a_recent"])
    assert np.isnan(halted["ret_b_recent"])


def test_rejects_unusable_inputs():
    single = make_closes({"A": gbm_returns(1, N)})
    with pytest.raises(ValueError, match="need 2 tickers"):
        analytics.rank_inverse_pairs(single, lookback=L, min_periods=30)

    with pytest.raises(ValueError, match="need 151 daily returns, got 150"):
        analytics.rank_inverse_pairs(make_closes(_independent(3)), lookback=N + 1)

    closes = make_closes(_independent(3))
    with pytest.raises(ValueError, match="lookback must be at least 1"):
        analytics.rank_inverse_pairs(closes, lookback=0)
    with pytest.raises(ValueError, match="recent must be at least 1"):
        analytics.rank_inverse_pairs(closes, recent=0)
    with pytest.raises(ValueError, match="min_periods must be at least 3"):
        analytics.rank_inverse_pairs(closes, min_periods=2)
    with pytest.raises(ValueError, match=r"min_periods \(40\) cannot exceed lookback \(30\)"):
        analytics.rank_inverse_pairs(closes, lookback=30, min_periods=40)

    with pytest.raises(ValueError, match="top must be at least 1"):
        analytics.select_pairs(pd.DataFrame(), top=0)
    with pytest.raises(ValueError, match="min_abs_corr must be between 0 and 1"):
        analytics.select_pairs(pd.DataFrame(), min_abs_corr=1.5)
    with pytest.raises(ValueError, match="min_abs_corr must be between 0 and 1"):
        analytics.select_pairs(pd.DataFrame(), min_abs_corr=-0.2)
    with pytest.raises(ValueError, match="min_abs_corr must be between 0 and 1"):
        analytics.select_pairs(pd.DataFrame(), min_abs_corr=float("nan"))
