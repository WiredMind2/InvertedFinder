"""Break one rule of `inverted_finder/formation.py` at a time, by rewriting a
line of its source, and check that a test notices each break.

    python tests/mutations/formation_mutations.py

Exit status 0 when every break is noticed.
"""
import sys

import _runner
import test_formation

PATH = _runner.ROOT / "inverted_finder" / "formation.py"

BREAKS = {
    "universe: joining dates attached by position": (
        "joined = pd.Series(joined).reindex(window.columns)",
        "joined = pd.Series(pd.Series(joined).to_numpy(), index=[c for c in window.columns if c in pd.Series(joined).index])",
    ),
    "universe: no joining-date rule": (
        "& (joined < window.index[0]).fillna(False).to_numpy(dtype=bool)",
        "& np.ones(len(window.columns), dtype=bool)",
    ),
    "universe: no unchanged-price guard": (
        "& ((window == 0).mean() < limit).to_numpy()",
        "& np.ones(len(window.columns), dtype=bool)",
    ),
    "books: a window one return longer than the lookback": (
        "window = returns.iloc[stop - lookback : stop]",
        "window = returns.iloc[stop - lookback - 1 : stop]",
    ),
    "books: one session traded, not the whole month": (
        "end = int(np.flatnonzero(months == day.to_period(\"M\") + 1)[-1]) + 1",
        "end = int(np.flatnonzero(months == day.to_period(\"M\") + 1)[0]) + 1",
    ),
    "books: the last book dropped": (
        "ends = ends.iloc[:-1]  # the last complete month has no whole month after it",
        "ends = ends.iloc[:-2]  # the last complete month has no whole month after it",
    ),
    "books: the incomplete final month kept": (
        "    if ends.iloc[-1] < closing:\n        ends = ends.iloc[:-1]\n",
        "",
    ),
    "ranking: lagged correlations off by a part in ten thousand": (
        "lag_pearson=np.stack([correlation(lead, follow) for lead, follow in blocks]),",
        "lag_pearson=np.stack([correlation(lead, follow) * 1.0001 for lead, follow in blocks]),",
    ),
    "ranking: a delayed pair may lose to its same-day link": (
        "same_day[best.leader, best.follower],",
        "np.zeros_like(best.leader, dtype=float),",
    ),
    "ranking: the inverse mode sorted most positive first": (
        "-corr if mode == \"pairs\" else corr",
        "corr",
    ),
    "ranking: pairs above 0.9 allowed for the pairs rule": (
        "SAME_ISSUER = 0.90",
        "SAME_ISSUER = 2.0",
    ),
    "ranking: a pair's names follow the price columns' order (first)": (
        '"first": np.where(flipped, second, first),',
        '"first": first,',
    ),
    "ranking: a pair's names follow the price columns' order (second)": (
        '"second": np.where(flipped, first, second),',
        '"second": second,',
    ),
    "selection: a stock may sit in two pairs": (
        "        if row.first in taken or row.second in taken:\n            continue\n",
        "",
    ),
}


if __name__ == "__main__":
    sys.exit(1 if _runner.check(test_formation, "formation", BREAKS, PATH, "inverted_finder") else 0)
