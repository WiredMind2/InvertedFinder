"""The formation step of the backtests: which stocks, ranked how, at each
month-end.

Everything here uses prices up to the month-end and nothing later. The
ranking is the scan's own (`lagged._Scan` built from matrix products, tested
equal to `lagged._scan`), so a backtest selects what `run_scan.py --mode
lagged` would have selected that day. The protocol is `docs/backtest-protocol.md`.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import analytics, history, lagged

LOOKBACK = analytics.DEFAULT_LOOKBACK
MAX_LAG = lagged.DEFAULT_MAX_LAG
FIRST_BOOK = "2009-12"  # the protocol's first book; its month is traded in January 2010
LAST_BOOK = "2026-10"  # ... and its last; November 2026 is the last month traded
MIN_UNIVERSE = 10  # below this a month is not ranked
MAX_UNCHANGED = 0.30  # a frozen series (another security under a reused ticker) is never traded
SAME_ISSUER = 0.90  # two lines of one company for the pairs rule, not a pair
MODES = ("delayed", "inverse", "pairs")


@dataclass(frozen=True)
class Book:
    """One month: the stocks that could be traded, ranked on the window that
    ends at `formed_on`, for the month that ends at `traded[-1]`."""

    formed_on: pd.Timestamp
    traded: pd.DatetimeIndex
    tickers: list[str]
    returns: pd.DataFrame  # the formation window's daily returns, eligible stocks only
    scan: lagged._Scan  # the scan's matrices over `tickers`
    vol: np.ndarray  # formation volatility of each stock
    beta: np.ndarray  # formation beta of each stock to the benchmark
    beta_universe: np.ndarray  # ... and to the equal-weight universe of the book


def month_ends(days, first=None, last=None) -> list[pd.Timestamp]:
    """The month-ends a book can be formed at, from `first` to `last`: every
    month that is followed by a whole month of data to trade in. A file that
    stops before the last business day of its final month leaves that month
    out: it may be incomplete."""
    days = pd.DatetimeIndex(days)
    ends = days.to_series().groupby(days.to_period("M")).max()
    closing = ends.index[-1].to_timestamp() + pd.offsets.BMonthEnd(0)
    if ends.iloc[-1] < closing:
        ends = ends.iloc[:-1]
    ends = ends.iloc[:-1]  # the last complete month has no whole month after it
    if first is not None:
        ends = ends[ends.index >= pd.Period(first, freq="M")]
    if last is not None:
        ends = ends[ends.index <= pd.Period(last, freq="M")]
    return [pd.Timestamp(day) for day in ends]


def universe(window: pd.DataFrame, joined, limit: float = MAX_UNCHANGED) -> np.ndarray:
    """Which columns of the formation window may be traded: the stock joined
    the index before the window's first day, every return of the window is
    there, and fewer than `limit` of its days have an unchanged price.

    `joined` is looked up by ticker: a price frame and a member table are not
    in the same order."""
    joined = pd.Series(joined).reindex(window.columns)
    return (
        window.notna().all().to_numpy()
        & (joined < window.index[0]).fillna(False).to_numpy(dtype=bool)
        & ((window == 0).mean() < limit).to_numpy()
    )


def fast_scan(window: pd.DataFrame, max_lag: int = MAX_LAG) -> lagged._Scan:
    """What `lagged._scan` computes, from matrix products: for each lag its
    two blocks centred and ranked on themselves, as the scan does."""

    def correlation(lead: np.ndarray, follow: np.ndarray) -> np.ndarray:
        left = (lead - lead.mean(axis=0)) / lead.std(axis=0)
        right = (follow - follow.mean(axis=0)) / follow.std(axis=0)
        return left.T @ right / len(left)

    def ranks(block: np.ndarray) -> np.ndarray:
        return pd.DataFrame(block).rank().to_numpy()  # average ranks for ties, as the scan gives

    values = window.to_numpy(dtype=float)
    blocks = [(values[:-k], values[k:]) for k in range(1, max_lag + 1)]
    with np.errstate(invalid="ignore", divide="ignore"):
        return lagged._Scan(
            lag_pearson=np.stack([correlation(lead, follow) for lead, follow in blocks]),
            lag_rank=np.stack([correlation(ranks(lead), ranks(follow)) for lead, follow in blocks]),
            same_day_pearson=correlation(values, values),
            same_day_rank=correlation(ranks(values), ranks(values)),
        )


def books(
    source: history.History,
    first=FIRST_BOOK,
    last=LAST_BOOK,
    lookback: int = LOOKBACK,
    max_lag: int = MAX_LAG,
):
    """One Book per month-end from the `first` month to the `last` (YYYY-MM),
    the protocol's period unless told otherwise, formed one at a time: a year
    of matrices is more memory than a backtest needs to keep."""
    returns = analytics.daily_returns(source.close).iloc[1:]
    days = returns.index
    months = days.to_period("M")
    joined = source.members["joined"]
    benchmark = returns[history.BENCHMARK].to_numpy()
    for day in month_ends(days, first, last):
        stop = days.get_loc(day) + 1
        if stop < lookback:
            continue
        end = int(np.flatnonzero(months == day.to_period("M") + 1)[-1]) + 1  # the whole month after
        window = returns.iloc[stop - lookback : stop]
        keep = universe(window, joined)
        if keep.sum() < MIN_UNIVERSE:
            continue
        window = window.loc[:, keep]
        market = benchmark[stop - lookback : stop]
        yield Book(
            formed_on=pd.Timestamp(day),
            traded=days[stop:end],
            tickers=list(window.columns),
            returns=window,
            scan=fast_scan(window, max_lag),
            vol=window.std(ddof=1).to_numpy(),
            beta=_betas(window.to_numpy(), market),
            beta_universe=_betas(window.to_numpy(), window.mean(axis=1).to_numpy()),
        )


def ranked(book: Book, mode: str, min_abs_corr: float = 0.0) -> pd.DataFrame:
    """Every pair a mode may trade, best first, with what trading it needs:
    the two stocks, the lag (0 on the same day), the signed correlation and
    the strength it was ranked by."""
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    names = np.array(book.tickers)
    scan = book.scan
    if mode == "delayed":
        best = lagged._best(scan, len(scan.lag_pearson))
        strength = lagged.strength_of(scan.lag_pearson, scan.lag_rank)
        same_day = lagged.strength_of(scan.same_day_pearson, scan.same_day_rank)
        keep = lagged.passes(
            strength[best.lag, best.leader, best.follower],
            same_day[best.leader, best.follower],
            strength[best.lag, best.follower, best.leader],
            min_abs_corr,
            0.0,
        )
        leader, follower, lag = best.leader[keep], best.follower[keep], best.lag[keep]
        table = pd.DataFrame(
            {
                "first": names[leader],
                "second": names[follower],
                "lag": lag + 1,
                "strength": strength[lag, leader, follower],
                "correlation": scan.lag_pearson[lag, leader, follower],
                "rank_strength": scan.lag_rank[lag, leader, follower],
            }
        )
        order = np.lexsort(
            (
                table["second"].to_numpy(),
                table["first"].to_numpy(),
                -np.abs(table["rank_strength"].to_numpy()),
                -table["strength"].to_numpy(),
            )
        )  # the scan's order: strength, then the rank correlation's size, then names
        return table.iloc[order].reset_index(drop=True)

    left, right = np.triu_indices(len(names), 1)
    corr = scan.same_day_pearson[left, right]
    valid = np.isfinite(corr) & (corr <= SAME_ISSUER if mode == "pairs" else True)
    left, right, corr = left[valid], right[valid], corr[valid]
    first, second = names[left], names[right]
    flipped = first > second  # the alphabetically first ticker first, whatever the price columns' order
    table = pd.DataFrame(
        {
            "first": np.where(flipped, second, first),
            "second": np.where(flipped, first, second),
            "lag": 0,
            "strength": np.abs(corr),
            "correlation": corr,
            "rank_strength": scan.same_day_rank[left, right],
        }
    )
    order = np.lexsort(
        (table["second"].to_numpy(), table["first"].to_numpy(), -corr if mode == "pairs" else corr)
    )  # inverse: the most negative first; pairs: the most positive
    return table.iloc[order].reset_index(drop=True)


def select(book: Book, mode: str, n: int, min_abs_corr: float = 0.0) -> pd.DataFrame:
    """The n strongest pairs of a book in rank order, each stock in at most
    one of them. Fewer rows when the book runs out of pairs."""
    taken: set[str] = set()
    rows = []
    for row in ranked(book, mode, min_abs_corr).itertuples(index=False):
        if row.first in taken or row.second in taken:
            continue
        taken.update((row.first, row.second))
        rows.append(row)
        if len(rows) == n:
            break
    table = pd.DataFrame(rows, columns=["first", "second", "lag", "strength", "correlation", "rank_strength"])
    table.insert(0, "rank", range(1, len(table) + 1))
    return table


def _betas(values: np.ndarray, market: np.ndarray) -> np.ndarray:
    """Each column's beta to `market` over the window."""
    market = market - market.mean()
    centred = values - values.mean(axis=0)
    return (market @ centred) / (market @ market)
