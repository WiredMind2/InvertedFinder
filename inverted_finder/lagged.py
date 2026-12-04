"""Delayed pairs: one ticker's daily returns track another's from k days earlier.

For every pair, both directions and every lag from 1 to `max_lag` are tried on
the ranking window. A pair's leader, follower and lag are the combination with
the highest robust strength: the weaker of the Pearson and the rank (Spearman)
correlation, so a few extreme days cannot pass for a relationship. The same
measure is used for the same-day link, the reverse direction and the equally
long window before. A re-timed copy of the same returns says how many pairs
reach a threshold without any timing link between tickers.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .analytics import (
    ALPHA,
    DEFAULT_LOOKBACK,
    DEFAULT_MIN_PERIODS,
    DEFAULT_RECENT,
    check_settings as check_window_settings,
    check_thresholds as check_common_thresholds,
    correlation_stats,
    daily_returns,
    sidak_threshold,
)

DEFAULT_MAX_LAG = 5
DEFAULT_MIN_STRENGTH = 0.3
DEFAULT_MIN_EDGE = 0.0
DEFAULT_MIN_PRIOR = 0.0
MIN_CHANCE_TICKERS = 10
NULL_SEED = 2026

LAG_COLUMNS = [
    "rank",
    "leader",
    "follower",
    "lag_days",
    "strength",
    "corr_lag",
    "corr_lag_rank",
    "corr_same_day",
    "corr_same_day_rank",
    "corr_reverse",
    "corr_reverse_rank",
    "corr_lag_prior",
    "corr_lag_prior_rank",
    "stable",
    "sign_flip",
    "n",
    "t_stat",
    "p_value",
    "significant_sidak",
    "ret_leader_recent",
    "ret_follower_recent",
]


@dataclass(frozen=True)
class LagRanking:
    pairs: pd.DataFrame  # each pair's best leader, follower and lag, strongest first, without rank
    retained: int  # tickers with at least `min_periods` returns in the window
    excluded: list[str]  # tickers without
    correlations_tested: int  # computable (leader, follower, lag) combinations
    pairs_untested: int  # pairs with no computable combination
    sidak_alpha: float  # per-correlation level after Sidak correction
    sidak_min_abs_corr: float  # |corr| needed to pass it at the typical overlap
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    window_returns: int
    prior_start: pd.Timestamp | None  # out-of-sample window, None without history
    prior_end: pd.Timestamp | None
    prior_returns: int
    median_strength: float  # over the tested pairs' best combinations
    max_lag: int
    min_periods: int
    window: pd.DataFrame = field(repr=False)  # ranking-window returns, for the chance check


@dataclass(frozen=True)
class _Scan:
    lag_pearson: np.ndarray  # (lag, leader, follower)
    lag_rank: np.ndarray
    same_day_pearson: np.ndarray | None
    same_day_rank: np.ndarray | None


def strength_of(pearson, rank) -> np.ndarray:
    """The weaker of the two correlations; 0 when they disagree in sign."""
    pearson = np.asarray(pearson, dtype=float)
    rank = np.asarray(rank, dtype=float)
    known = np.isfinite(pearson) & np.isfinite(rank)
    weaker = np.minimum(np.abs(pearson), np.abs(rank))
    return np.where(~known, np.nan, np.where(np.sign(pearson) == np.sign(rank), weaker, 0.0))


def passes(
    strength, same_day, reverse, min_abs_corr: float | None, min_edge: float
) -> np.ndarray:
    """Selection rule, shared by the real scan and the chance check: the
    lagged strength clears `min_abs_corr` and beats the same-day and the
    reverse strength by `min_edge`. The edge must be verifiable. The reverse
    strength is the other direction at the same lag; the chosen direction
    never loses to the other one's best lag, so with no edge the reverse term
    adds nothing, and with one it rules out a link that is strong both ways."""
    strength = np.asarray(strength, dtype=float)
    same_day = np.asarray(same_day, dtype=float)
    reverse = np.asarray(reverse, dtype=float)
    minimum = 0.0 if min_abs_corr is None else min_abs_corr
    verifiable = np.isfinite(same_day) & np.isfinite(reverse)
    with np.errstate(invalid="ignore"):
        return (
            verifiable
            & (strength >= minimum)
            & (strength >= same_day + min_edge)
            & (strength >= reverse + min_edge)
        )


def check_settings(max_lag: int, lookback: int, recent: int, min_periods: int) -> None:
    """Raise ValueError for settings that cannot produce a delayed ranking."""
    check_window_settings(lookback, recent, min_periods)
    if max_lag < 1:
        raise ValueError("max_lag must be at least 1")
    if max_lag > lookback - min_periods:
        raise ValueError(
            f"max_lag ({max_lag}) is too large for lookback ({lookback}) "
            f"and min_periods ({min_periods})"
        )


def check_thresholds(
    min_abs_corr: float | None, min_edge: float | None, min_prior: float
) -> None:
    """Raise ValueError for a selection threshold outside 0..1."""
    check_common_thresholds(min_abs_corr, min_prior)
    if min_edge is not None and not 0.0 <= min_edge <= 1.0:
        raise ValueError("min_edge must be between 0 and 1")


def rank_lagged_pairs(
    closes: pd.DataFrame,
    max_lag: int = DEFAULT_MAX_LAG,
    lookback: int = DEFAULT_LOOKBACK,
    recent: int = DEFAULT_RECENT,
    min_periods: int = DEFAULT_MIN_PERIODS,
    alpha: float = ALPHA,
) -> LagRanking:
    """Find, for every pair, the leader, follower and lag with the strongest
    robust correlation over the last `lookback` daily returns."""
    check_settings(max_lag, lookback, recent, min_periods)
    returns = daily_returns(closes).iloc[1:]  # drop the leading all-NaN row
    if len(returns) < lookback:
        raise ValueError(f"need {lookback} daily returns, got {len(returns)}")

    window = returns.iloc[-lookback:]
    prior = returns.iloc[-2 * lookback : -lookback]
    tickers = sorted(t for t in closes.columns if window[t].notna().sum() >= min_periods)
    excluded = [t for t in closes.columns if t not in tickers]
    if len(tickers) < 2:
        raise ValueError(
            f"need 2 tickers with {min_periods} returns in the window, got {len(tickers)}"
        )
    window = window[tickers].copy()
    prior = prior.reindex(columns=tickers)
    size = len(tickers)

    now = _scan(window, max_lag, min_periods)
    before = _scan(prior, max_lag, min_periods, same_day=False) if len(prior) else None
    best = _best(now, max_lag)
    leader, follower, lag_of = best.leader, best.follower, best.lag

    if len(leader):
        lag_pearson = now.lag_pearson[lag_of, leader, follower]
        lag_rank = now.lag_rank[lag_of, leader, follower]
        prior_pearson, prior_rank = _before_values(before, lag_of, leader, follower)
        present = window.notna().to_numpy(dtype=int)
        overlap = np.stack([present[:-k].T @ present[k:] for k in range(1, max_lag + 1)])
        n = overlap[lag_of, leader, follower]
        t_stat, p_value = correlation_stats(lag_rank, n)  # the robust statistic
        sidak_alpha = sidak_threshold(alpha, best.correlations_tested)
        df = float(np.median(n)) - 2.0
        t_star = stats.t.isf(sidak_alpha / 2.0, df)
        recent_returns = _recent_returns(closes, tickers, recent)
        pairs = pd.DataFrame(
            {
                "leader": [tickers[k] for k in leader],
                "follower": [tickers[k] for k in follower],
                "lag_days": lag_of + 1,
                "strength": strength_of(lag_pearson, lag_rank),
                "corr_lag": lag_pearson,
                "corr_lag_rank": lag_rank,
                "corr_same_day": now.same_day_pearson[leader, follower],
                "corr_same_day_rank": now.same_day_rank[leader, follower],
                "corr_reverse": now.lag_pearson[lag_of, follower, leader],
                "corr_reverse_rank": now.lag_rank[lag_of, follower, leader],
                "corr_lag_prior": prior_pearson,
                "corr_lag_prior_rank": prior_rank,
                "n": n,
                "t_stat": t_stat,
                "p_value": p_value,
                "significant_sidak": p_value < sidak_alpha,
                "ret_leader_recent": recent_returns[leader],
                "ret_follower_recent": recent_returns[follower],
            }
        )
        prior_strength = strength_of(pairs["corr_lag_prior"], pairs["corr_lag_prior_rank"])
        same_day_strength = strength_of(pairs["corr_same_day"], pairs["corr_same_day_rank"])
        same_sign = np.sign(pairs["corr_lag_rank"]) == np.sign(pairs["corr_lag"])
        pairs["stable"] = (prior_strength > 0) & same_sign & (
            np.sign(pairs["corr_lag_prior_rank"]) == np.sign(pairs["corr_lag"])
        )
        pairs["sign_flip"] = (same_day_strength > 0) & (
            np.sign(pairs["corr_same_day_rank"]) != np.sign(pairs["corr_lag"])
        )
        pairs = pairs.sort_values(
            ["strength", "corr_lag_rank", "leader", "follower"],
            ascending=[False, False, True, True],
            key=lambda col: col.abs() if col.name == "corr_lag_rank" else col,
            kind="mergesort",
        )
        pairs = pairs.reset_index(drop=True)
        pairs = pairs[[c for c in LAG_COLUMNS if c != "rank"]]
        sidak_min_abs_corr = float(t_star / np.sqrt(t_star * t_star + df))
        median_strength = float(np.median(pairs["strength"]))
    else:
        pairs = pd.DataFrame(columns=[c for c in LAG_COLUMNS if c != "rank"])
        sidak_alpha, sidak_min_abs_corr, median_strength = alpha, float("nan"), float("nan")

    return LagRanking(
        pairs=pairs,
        retained=size,
        excluded=excluded,
        correlations_tested=best.correlations_tested,
        pairs_untested=best.pairs_untested,
        sidak_alpha=sidak_alpha,
        sidak_min_abs_corr=sidak_min_abs_corr,
        window_start=window.index[0],
        window_end=window.index[-1],
        window_returns=len(window),
        prior_start=prior.index[0] if len(prior) else None,
        prior_end=prior.index[-1] if len(prior) else None,
        prior_returns=len(prior),
        median_strength=median_strength,
        max_lag=max_lag,
        min_periods=min_periods,
        window=window,
    )


def select_pairs(
    pairs: pd.DataFrame,
    min_abs_corr: float | None = DEFAULT_MIN_STRENGTH,
    min_edge: float = DEFAULT_MIN_EDGE,
    min_prior: float = DEFAULT_MIN_PRIOR,
    stable_only: bool = False,
    top: int | None = None,
) -> pd.DataFrame:
    """Keep the pairs that pass `passes` (all of them when `min_abs_corr` is
    None; the edge still applies); only pairs whose prior-window strength has
    the same sign and is at least `min_prior` if asked; at most `top`,
    numbered 1..K."""
    check_thresholds(min_abs_corr, min_edge, min_prior)
    if top is not None and top < 1:
        raise ValueError("top must be at least 1")
    kept = pairs[
        passes(
            pairs["strength"],
            strength_of(pairs["corr_same_day"], pairs["corr_same_day_rank"]),
            strength_of(pairs["corr_reverse"], pairs["corr_reverse_rank"]),
            min_abs_corr,
            min_edge,
        )
    ]
    if min_prior:
        prior_strength = pd.Series(
            strength_of(pairs["corr_lag_prior"], pairs["corr_lag_prior_rank"]),
            index=pairs.index,
        )
        kept = kept[kept["stable"] & (prior_strength.loc[kept.index] >= min_prior)]
    if stable_only:
        kept = kept[kept["stable"]]
    kept = kept.head(top).copy()
    kept.insert(0, "rank", range(1, len(kept) + 1))
    return kept[LAG_COLUMNS]  # the index still points into `pairs`


def chance_hits(
    ranking: LagRanking,
    min_abs_corr: float | None = DEFAULT_MIN_STRENGTH,
    min_edge: float = DEFAULT_MIN_EDGE,
    seed: int = NULL_SEED,
) -> float | None:
    """Pairs that would pass the thresholds with no timing link between
    tickers; None below MIN_CHANCE_TICKERS, where the copy's market part
    would be made of the pair's own returns.

    Each ticker's returns are split into the part explained by the market (the
    cross-sectional mean of the window) and the rest; the rest is rotated by
    its own offset (never zero) and the market part is kept. That preserves
    same-day co-movement, fat tails and volatility clusters, and removes
    lead-lag between tickers. A pair whose two offsets lie within `max_lag`
    of each other would keep a shifted copy of its same-day link, so such
    pairs are left out and the count is scaled up to all pairs. Each pair's
    same-day link is taken as observed (it is symmetric and carries no
    timing)."""
    if ranking.retained < MIN_CHANCE_TICKERS:
        return None
    ok, uncollided, _, _ = _surrogate_hits(ranking, min_abs_corr, min_edge, seed)
    eligible = int(uncollided.sum())
    if not eligible:
        return None
    return int((ok & uncollided).sum()) * len(ok) / eligible


def prior_chance(n: int, min_prior: float) -> float:
    """Probability that a correlation of pure noise, over `n` observations,
    has a given sign and a magnitude of at least `min_prior`."""
    if min_prior <= 0:
        return 0.5
    t = min_prior * np.sqrt((n - 2) / (1.0 - min_prior * min_prior))
    return float(stats.t.sf(t, n - 2))


@dataclass(frozen=True)
class _Best:
    leader: np.ndarray
    follower: np.ndarray
    lag: np.ndarray
    correlations_tested: int
    pairs_untested: int


def _best(scan: _Scan, max_lag: int) -> _Best:
    """For every pair, the leader, follower and lag with the highest strength.
    Exact ties go to the first lag and to the ticker that comes first
    alphabetically as the leader."""
    strength = strength_of(scan.lag_pearson, scan.lag_rank)
    size = strength.shape[1]
    finite = np.isfinite(strength)
    correlations_tested = int((finite & ~np.eye(size, dtype=bool)).sum())
    filled = np.where(finite, strength, -1.0)
    best_lag = filled.argmax(axis=0)
    best = filled.max(axis=0)  # -1 where no lag works in that direction
    i, j = np.triu_indices(size, k=1)
    first_leads = best[i, j] >= best[j, i]
    tested = (best[i, j] >= 0) | (best[j, i] >= 0)
    leader = np.where(first_leads, i, j)[tested]
    follower = np.where(first_leads, j, i)[tested]
    lag = np.where(first_leads, best_lag[i, j], best_lag[j, i])[tested]
    return _Best(leader, follower, lag, correlations_tested, int(len(i) - tested.sum()))


def _scan(
    window: pd.DataFrame, max_lag: int, min_periods: int, same_day: bool = True, exact_ranks: bool = True
) -> _Scan:
    # Each lag ranks its own aligned blocks, so the rank correlation is the
    # Spearman correlation of that sample.
    blocks = [
        (window.iloc[:-k].reset_index(drop=True), window.iloc[k:].reset_index(drop=True))
        for k in range(1, max_lag + 1)
    ]
    return _Scan(
        lag_pearson=np.stack([_between(lead, follow, min_periods) for lead, follow in blocks]),
        lag_rank=np.stack(
            [_rank_between(lead, follow, min_periods, exact_ranks) for lead, follow in blocks]
        ),
        same_day_pearson=_square(window, min_periods) if same_day else None,
        same_day_rank=_square(window.rank(), min_periods) if same_day else None,
    )


def _before_values(
    before: _Scan | None, lag_of, leader, follower
) -> tuple[np.ndarray, np.ndarray]:
    if before is None:
        empty = np.full(len(leader), np.nan)
        return empty, empty.copy()
    return before.lag_pearson[lag_of, leader, follower], before.lag_rank[lag_of, leader, follower]


def _surrogate_hits(
    ranking: LagRanking, min_abs_corr: float | None, min_edge: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each tested pair (as leader and follower indices): whether it
    passes on the re-timed copy, and whether the copy leaves its same-day
    link where it was."""
    window = ranking.window
    real_same_day = strength_of(
        _square(window, ranking.min_periods), _square(window.rank(), ranking.min_periods)
    )
    market = window.mean(axis=1)
    betas = window.apply(lambda col: col.cov(market) / market.var()).fillna(0.0)
    fitted = pd.DataFrame(
        np.outer(market.to_numpy(dtype=float), betas.to_numpy(dtype=float)),
        index=window.index,
        columns=window.columns,
    )
    residual = window - fitted
    rng = np.random.default_rng(seed)
    offsets = rng.integers(1, len(window), size=window.shape[1])
    scrambled = fitted + pd.DataFrame(
        {t: np.roll(residual[t].to_numpy(), int(o)) for t, o in zip(window.columns, offsets)},
        index=window.index,
    )
    # The rotations scatter every gap to its own row, so an exact ranking per
    # pair would cost a block per pair here; the approximation is far below
    # the noise of a null model.
    scan = _scan(
        scrambled, ranking.max_lag, ranking.min_periods, same_day=False, exact_ranks=False
    )
    best = _best(scan, ranking.max_lag)
    leader, follower, lag_of = best.leader, best.follower, best.lag
    first, second = np.minimum(leader, follower), np.maximum(leader, follower)
    ok = passes(
        strength_of(scan.lag_pearson, scan.lag_rank)[lag_of, leader, follower],
        real_same_day[first, second],
        strength_of(
            scan.lag_pearson[lag_of, follower, leader], scan.lag_rank[lag_of, follower, leader]
        ),
        min_abs_corr,
        min_edge,
    )
    uncollided = _uncollided(offsets, len(window), ranking.max_lag)[leader, follower]
    return ok, uncollided, leader, follower


def _uncollided(offsets, size: int, max_lag: int) -> np.ndarray:
    """For every ordered pair of tickers: whether rotating each by its own
    offset keeps them more than `max_lag` apart, so that a same-day link
    between them cannot reappear as a lagged one."""
    offsets = np.asarray(offsets)
    gap = (offsets[:, None] - offsets[None, :]) % size
    return np.minimum(gap, size - gap) > max_lag


def _between(lead: pd.DataFrame, follow: pd.DataFrame, min_periods: int) -> np.ndarray:
    """corr(lead[t], follow[t]) for every ordered pair: the row leads the
    column. All NaN when there is nothing to compare."""
    size = lead.shape[1]
    if lead.empty:
        return np.full((size, size), np.nan)
    both = pd.concat([lead.add_suffix("->"), follow.add_suffix("<-")], axis=1)
    corr = both.corr(min_periods=min_periods)
    return corr.loc[
        [f"{t}->" for t in lead.columns], [f"{t}<-" for t in lead.columns]
    ].to_numpy()


def _rank_between(
    lead: pd.DataFrame, follow: pd.DataFrame, min_periods: int, exact: bool = True
) -> np.ndarray:
    """Spearman correlation for every ordered pair: the row leads the column.

    Spearman ranks the rows a pair shares, so with gaps the exact value needs
    a ranking per pair. `exact` groups the series by where they have values
    and ranks every group of leaders against every group of followers over
    the rows that pair of groups shares: a handful of blocks for a market
    that misses a day, exact for every pair. Without it each series is ranked
    over its own values once: the same thing when nothing is missing, a small
    approximation otherwise, and the only cheap option when every series has
    gaps of its own, as in the re-timed copy."""
    if not exact or lead.empty:
        return _between(lead.rank(), follow.rank(), min_periods)
    ranks = np.full((lead.shape[1], lead.shape[1]), np.nan)
    for lead_rows, lead_cols in _group_by_pattern(lead):
        for follow_rows, follow_cols in _group_by_pattern(follow):
            rows = lead_rows & follow_rows
            if rows.sum() < min_periods:
                continue
            ranks[np.ix_(lead_cols, follow_cols)] = _correlation(
                lead.iloc[rows, lead_cols].rank().to_numpy(dtype=float),
                follow.iloc[rows, follow_cols].rank().to_numpy(dtype=float),
            )
    return ranks


def _group_by_pattern(block: pd.DataFrame) -> list[tuple[np.ndarray, list[int]]]:
    """Columns of `block` grouped by where they have values: the shared
    pattern of the group, and the positions of its columns."""
    present = block.notna().to_numpy()
    groups: dict[bytes, list[int]] = {}
    for position in range(block.shape[1]):
        groups.setdefault(present[:, position].tobytes(), []).append(position)
    return [(present[:, columns[0]], columns) for columns in groups.values()]


def _correlation(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Pearson correlation of every column of `left` with every column of
    `right`, over the rows both have (all of them: NaN for a constant column)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        left = (left - left.mean(axis=0)) / left.std(axis=0)
        right = (right - right.mean(axis=0)) / right.std(axis=0)
        return left.T @ right / len(left)


def _square(block: pd.DataFrame, min_periods: int) -> np.ndarray:
    if block.empty:
        return np.full((block.shape[1], block.shape[1]), np.nan)
    return block.corr(min_periods=min_periods).to_numpy()


def _recent_returns(closes: pd.DataFrame, tickers: list[str], recent: int) -> np.ndarray:
    """Return of each ticker over the last `recent` closes, in `tickers` order."""
    if len(closes) <= recent:
        return np.full(len(tickers), np.nan)
    prices = closes[tickers]
    return (prices.iloc[-1] / prices.iloc[-1 - recent] - 1.0).to_numpy(dtype=float)
