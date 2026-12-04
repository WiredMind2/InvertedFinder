"""Inverse-pair statistics over daily returns: pure functions, no I/O.

For every unordered pair of tickers, the ranking window (the last `lookback`
daily returns) gives a correlation, and the equally long window just before it
gives an out-of-sample check (`corr_prior`). Observations are pairwise-complete,
so one short-history ticker never shortens anyone else's window.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
DEFAULT_LOOKBACK = 126
DEFAULT_RECENT = 5
DEFAULT_MIN_PERIODS = 60

REPORT_COLUMNS = [
    "rank",
    "ticker_a",
    "ticker_b",
    "corr",
    "corr_prior",
    "stable",
    "n",
    "t_stat",
    "p_value",
    "significant_sidak",
    "corr_first_half",
    "corr_second_half",
    "ret_a_recent",
    "ret_b_recent",
]

_EPS = 1e-12


@dataclass(frozen=True)
class PairRanking:
    pairs: pd.DataFrame  # every tested pair, most negative first, without rank
    retained: int  # tickers with at least `min_periods` returns in the window
    excluded: list[str]  # tickers without
    pairs_tested: int  # pairs with a computable correlation, before any filter
    pairs_untested: int  # retained pairs whose overlap fell below `min_periods`
    sidak_alpha: float  # per-pair significance level after Sidak correction
    sidak_min_abs_corr: float  # |corr| needed to pass it at the typical overlap
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    window_returns: int  # return rows in the ranking window
    prior_start: pd.Timestamp | None  # out-of-sample window, None without history
    prior_end: pd.Timestamp | None
    prior_returns: int  # return rows in the prior window, at most `lookback`
    median_corr: float


def daily_returns(closes: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns. A missing price gives NaN returns, never a
    forward-filled zero: pandas 3 does not fill by default."""
    return closes.pct_change()


def correlation_stats(corr, n) -> tuple[np.ndarray, np.ndarray]:
    """t-statistic and two-sided p-value of each correlation (H0: rho = 0)."""
    r = np.clip(np.asarray(corr, dtype=float), -1.0 + _EPS, 1.0 - _EPS)
    df = np.asarray(n, dtype=float) - 2.0
    t = r * np.sqrt(df / (1.0 - r * r))
    p = 2.0 * stats.t.sf(np.abs(t), df)
    return t, p


def check_settings(lookback: int, recent: int, min_periods: int) -> None:
    """Raise ValueError for window settings that cannot produce a ranking."""
    if lookback < 1:
        raise ValueError("lookback must be at least 1")
    if recent < 1:
        raise ValueError("recent must be at least 1")
    if min_periods < 3:
        raise ValueError("min_periods must be at least 3")
    if min_periods > lookback:
        raise ValueError(
            f"min_periods ({min_periods}) cannot exceed lookback ({lookback})"
        )


def check_thresholds(min_abs_corr: float | None, min_prior: float) -> None:
    """Raise ValueError for a selection threshold outside 0..1."""
    if min_abs_corr is not None and not 0.0 <= min_abs_corr <= 1.0:
        raise ValueError("min_abs_corr must be between 0 and 1")
    if not 0.0 <= min_prior <= 1.0:
        raise ValueError("min_prior must be between 0 and 1")


def rank_inverse_pairs(
    closes: pd.DataFrame,
    lookback: int = DEFAULT_LOOKBACK,
    recent: int = DEFAULT_RECENT,
    min_periods: int = DEFAULT_MIN_PERIODS,
    alpha: float = ALPHA,
) -> PairRanking:
    """Correlate every pair of tickers over the last `lookback` daily returns."""
    check_settings(lookback, recent, min_periods)
    returns = daily_returns(closes).iloc[1:]  # drop the leading all-NaN row
    if len(returns) < lookback:
        raise ValueError(f"need {lookback} daily returns, got {len(returns)}")

    window = returns.iloc[-lookback:]
    prior = returns.iloc[-2 * lookback : -lookback]
    prior_start = prior.index[0] if len(prior) else None
    prior_end = prior.index[-1] if len(prior) else None
    prior_returns = len(prior)
    kept = sorted(t for t in closes.columns if window[t].notna().sum() >= min_periods)
    excluded = [t for t in closes.columns if t not in kept]
    if len(kept) < 2:
        raise ValueError(
            f"need 2 tickers with {min_periods} returns in the window, got {len(kept)}"
        )
    window = window[kept]
    prior = prior.reindex(columns=kept)

    tickers = kept
    i, j = np.triu_indices(len(tickers), k=1)
    corr = _upper(window.corr(min_periods=min_periods), i, j)
    valid = np.isfinite(corr)
    if valid.any():
        present = window.notna().to_numpy(dtype=int)
        overlap = _upper(present.T @ present, i, j)
        r, n = corr[valid], overlap[valid]
        half = lookback // 2
        half_min = max(3, min_periods // 2)
        t_stat, p_value = correlation_stats(r, n)
        pairs_tested = int(valid.sum())
        sidak_alpha = sidak_threshold(alpha, pairs_tested)
        df = float(np.median(n)) - 2.0
        t_star = stats.t.isf(sidak_alpha / 2.0, df)
        sidak_min_abs_corr = float(t_star / np.sqrt(t_star * t_star + df))
        recent_ret = _recent_returns(closes, tickers, recent)
        pairs = pd.DataFrame(
            {
                "ticker_a": [tickers[k] for k in i[valid]],
                "ticker_b": [tickers[l] for l in j[valid]],
                "corr": r,
                "corr_prior": _upper(prior.corr(min_periods=min_periods), i, j)[valid],
                "corr_first_half": _upper(
                    window.iloc[:half].corr(min_periods=half_min), i, j
                )[valid],
                "corr_second_half": _upper(
                    window.iloc[half:].corr(min_periods=half_min), i, j
                )[valid],
                "n": n,
                "t_stat": t_stat,
                "p_value": p_value,
                "significant_sidak": p_value < sidak_alpha,
                "ret_a_recent": recent_ret[i[valid]],
                "ret_b_recent": recent_ret[j[valid]],
            }
        )
        pairs["stable"] = (pairs["corr"] < 0) & (pairs["corr_prior"] < 0)
        pairs = pairs.sort_values(["corr", "ticker_a", "ticker_b"], kind="mergesort")
        pairs = pairs.reset_index(drop=True)
        pairs = pairs[[c for c in REPORT_COLUMNS if c != "rank"]]
        median_corr = float(np.median(r))
    else:
        pairs = pd.DataFrame(columns=[c for c in REPORT_COLUMNS if c != "rank"])
        pairs_tested, sidak_alpha, sidak_min_abs_corr, median_corr = 0, alpha, float("nan"), float("nan")

    return PairRanking(
        pairs=pairs,
        retained=len(tickers),
        excluded=excluded,
        pairs_tested=pairs_tested,
        pairs_untested=len(i) - pairs_tested,
        sidak_alpha=sidak_alpha,
        sidak_min_abs_corr=sidak_min_abs_corr,
        window_start=window.index[0],
        window_end=window.index[-1],
        window_returns=len(window),
        prior_start=prior_start,
        prior_end=prior_end,
        prior_returns=prior_returns,
        median_corr=median_corr,
    )


def select_pairs(
    pairs: pd.DataFrame,
    min_abs_corr: float | None = 0.0,
    stable_only: bool = False,
    top: int | None = None,
    min_prior: float = 0.0,
) -> pd.DataFrame:
    """Keep pairs with `corr <= -min_abs_corr` (all of them when `min_abs_corr`
    is None), only the stable ones if asked, only those whose prior-window
    correlation reaches `min_prior` in magnitude if asked, at most `top`,
    numbered 1..K."""
    if top is not None and top < 1:
        raise ValueError("top must be at least 1")
    check_thresholds(min_abs_corr, min_prior)
    kept = pairs
    if min_abs_corr is not None:
        kept = kept[kept["corr"] <= -min_abs_corr]
    if stable_only:
        kept = kept[kept["stable"]]
    if min_prior:
        kept = kept[kept["stable"] & (kept["corr_prior"].abs() >= min_prior)]
    kept = kept.head(top).copy()
    kept.insert(0, "rank", range(1, len(kept) + 1))
    return kept[REPORT_COLUMNS]  # the index still points into `pairs`


def sidak_threshold(alpha: float, tests: int) -> float:
    """Per-pair significance level that keeps the family-wise error at `alpha`."""
    return 1.0 - (1.0 - alpha) ** (1.0 / tests)


def _upper(matrix, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Upper-triangle values of a square matrix; NaN when the matrix is empty."""
    values = np.asarray(matrix)
    if values.size == 0:
        return np.full(len(i), np.nan)
    return values[i, j]


def _recent_returns(closes: pd.DataFrame, tickers: list[str], recent: int) -> np.ndarray:
    """Return of each ticker over the last `recent` closes, in `tickers` order."""
    if len(closes) <= recent:
        return np.full(len(tickers), np.nan)
    prices = closes[tickers]
    return (prices.iloc[-1] / prices.iloc[-1 - recent] - 1.0).to_numpy(dtype=float)
