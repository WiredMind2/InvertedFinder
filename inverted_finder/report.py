"""Terminal tables and CSV export for selected pairs.

Tables are ASCII only, so they survive a cp1252 Windows console. The CSV
keeps the canonical column names and full-precision values. The inverse mode
and the delayed mode each have their own columns, legend and summary.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import lagged
from .analytics import REPORT_COLUMNS, PairRanking

_HEADERS = [
    "#", "A", "B", "corr", "prior", "stab", "n", "t_stat",
    "p_val", "sidak", "half1", "half2", "ret_A", "ret_B",
]
_TICKER_COLUMNS = {1, 2}
_NO_PAIRS = "No pairs qualify with these settings."
_LEGEND = (
    "corr: return correlation in the window | prior: same, in the window before "
    "| stab: negative in both\n"
    "p_val: two-sided | sidak: p_val under the Sidak threshold for the number of "
    "tests | half1/half2: window halves\n"
    "ret_A/ret_B: return over the last N closes"
)
_LAG_HEADERS = [
    "#", "leader", "follower", "days", "strength", "corr", "rank", "day0",
    "revrs", "prior", "stab", "flip", "n", "p_val", "sidak",
]
_LAG_LEGEND = (
    "leader/follower: the follower's return tracks the leader's from `days` days earlier\n"
    "strength: the weaker of corr and rank, so a few extreme days cannot carry a pair\n"
    "corr: Pearson | rank: Spearman | day0/revrs/prior: strength for the same-day link, the\n"
    "reverse direction, the window before | stab: non-zero strength with the same sign in the\n"
    "window before (50% by chance) | flip: same-day and lagged signs differ\n"
    "p_val: of the rank correlation, two-sided | sidak: p_val under the Sidak threshold"
)


def format_table(selected: pd.DataFrame, recent: int) -> str:
    """Aligned ASCII table of inverse pairs: a header, a legend, one row each."""
    if selected.empty:
        return _NO_PAIRS
    rows = [
        [
            str(int(pair["rank"])),
            str(pair["ticker_a"]),
            str(pair["ticker_b"]),
            _signed(pair["corr"], 3),
            _signed(pair["corr_prior"], 3),
            _yes_no(pair["stable"]),
            str(int(pair["n"])),
            _signed(pair["t_stat"], 2),
            _p_value(pair["p_value"]),
            _yes_no(pair["significant_sidak"]),
            _signed(pair["corr_first_half"], 3),
            _signed(pair["corr_second_half"], 3),
            _percent(pair["ret_a_recent"]),
            _percent(pair["ret_b_recent"]),
        ]
        for _, pair in selected.iterrows()
    ]
    headers = _HEADERS[:-2] + [f"ret_A({recent}d)", f"ret_B({recent}d)"]
    return _render(headers, rows, _LEGEND)


def format_lagged_table(selected: pd.DataFrame) -> str:
    """Aligned ASCII table of delayed pairs: a header, a legend, one row each."""
    if selected.empty:
        return _NO_PAIRS
    rows = [
        [
            str(int(pair["rank"])),
            str(pair["leader"]),
            str(pair["follower"]),
            str(int(pair["lag_days"])),
            f"{pair['strength']:.3f}",
            _signed(pair["corr_lag"], 3),
            _signed(pair["corr_lag_rank"], 3),
            _robust(pair["corr_same_day"], pair["corr_same_day_rank"]),
            _robust(pair["corr_reverse"], pair["corr_reverse_rank"]),
            _robust(pair["corr_lag_prior"], pair["corr_lag_prior_rank"]),
            _yes_no(pair["stable"]),
            _yes_no(pair["sign_flip"]),
            str(int(pair["n"])),
            _p_value(pair["p_value"]),
            _yes_no(pair["significant_sidak"]),
        ]
        for _, pair in selected.iterrows()
    ]
    return _render(_LAG_HEADERS, rows, _LAG_LEGEND)


def summary_lines(
    ranking: PairRanking,
    selected: pd.DataFrame,
    qualifying: int,
    out_path=None,
) -> list[str]:
    """Inverse-mode footer: what was tested, the Sidak bar, the windows, what
    is shown."""
    pairs = ranking.pairs
    tested = f"Pairs tested: {ranking.pairs_tested:,} across {ranking.retained} tickers"
    if ranking.pairs_untested:
        tested += f"; {ranking.pairs_untested:,} skipped, too little overlap"
    if ranking.excluded:
        tested += f"; excluded, too few returns in the window: {', '.join(ranking.excluded)}"
    if ranking.pairs_tested:
        sidak = (
            f"Sidak threshold for {ranking.pairs_tested:,} tests: p < "
            f"{ranking.sidak_alpha:.2e} (about |corr| >= {ranking.sidak_min_abs_corr:.3f} "
            "at the typical overlap)"
        )
    else:
        sidak = "Sidak threshold: n/a, no pair could be tested"
    median = "n/a" if pd.isna(ranking.median_corr) else f"{ranking.median_corr:+.3f}"
    shown = f"Showing {len(selected):,} of {qualifying:,} qualifying pairs"
    if out_path is not None:
        shown += f"; CSV written to {out_path}"
    return [
        tested,
        f"Median pairwise correlation: {median}; negative: {(pairs['corr'] < 0).sum():,}; "
        f"stable: {int(pairs['stable'].sum()):,}",
        sidak,
        _windows(ranking),
        _prior_window(ranking),
        shown,
    ]


def lagged_summary_lines(
    ranking: lagged.LagRanking,
    shown: pd.DataFrame,
    qualifying: pd.DataFrame,
    base: int,
    chance: float | None,
    min_abs_corr: float | None,
    out_path=None,
) -> list[str]:
    """Delayed-mode footer: what was tested, the Sidak bar, the chance check,
    how the shown pairs hold up out of sample, the windows, what is shown."""
    tested = (
        f"Delayed pairs: {ranking.correlations_tested:,} leader-follower-lag "
        f"correlations tested (lags 1 to {ranking.max_lag}) across {ranking.retained} tickers"
    )
    if ranking.pairs_untested:
        tested += f"; {ranking.pairs_untested:,} pairs skipped, too little overlap"
    if ranking.excluded:
        tested += f"; excluded, too few returns in the window: {', '.join(ranking.excluded)}"
    median = "n/a" if pd.isna(ranking.median_strength) else f"{ranking.median_strength:.3f}"
    if ranking.correlations_tested:
        sidak = (
            f"Sidak threshold for {ranking.correlations_tested:,} tests: p < "
            f"{ranking.sidak_alpha:.2e} (about |rank corr| >= {ranking.sidak_min_abs_corr:.3f})"
        )
    else:
        sidak = "Sidak threshold: n/a, no correlation could be tested"
    significant = int(qualifying["significant_sidak"].sum())
    passed = "pass the strength and edge filters"
    if min_abs_corr is not None:
        passed = f"pass the strength {min_abs_corr:.2f} and edge filters"
    if chance is None:
        chance_line = (
            f"Chance check: skipped, fewer than {lagged.MIN_CHANCE_TICKERS} tickers "
            "(the copy would reuse the pair's own returns)"
        )
    else:
        chance_line = (
            f"Chance check: {base:,} pairs {passed}; about {_count(chance)} would pass in a copy "
            "of the same returns with no timing link between tickers"
        )
    # The chance rate of a prior strength needs the prior window's own overlap,
    # which is shorter when there was less history than a full window.
    n_prior = (shown["n"] - (ranking.window_returns - ranking.prior_returns)).clip(lower=3)
    expected = 0.0
    if ranking.prior_returns:
        expected = float(sum(lagged.prior_chance(int(n), 0.2) for n in n_prior))
    prior_strength = lagged.strength_of(shown["corr_lag_prior"], shown["corr_lag_prior_rank"])
    persistent = int((shown["stable"] & (prior_strength >= 0.2)).sum()) if len(shown) else 0
    leaders = shown["leader"].value_counts()
    persistence = (
        f"Of the {len(shown):,} shown: stable {int(shown['stable'].sum()):,} (50% by chance); "
        f"same sign and prior strength >= 0.20: {persistent:,} "
        f"(at most about {expected:.1f} by chance)"
    )
    if len(leaders):
        persistence += (
            f"; {len(leaders)} distinct leaders, most frequent {leaders.index[0]} "
            f"({int(leaders.iloc[0])} rows)"
        )
    shown_line = f"Showing {len(shown):,} of {len(qualifying):,} qualifying pairs"
    if out_path is not None:
        shown_line += f"; CSV written to {out_path}"
    return [
        tested,
        f"Median of each pair's best strength: {median} | {sidak}; "
        f"{significant:,} of the {len(qualifying):,} qualifying pairs clear it",
        chance_line,
        persistence,
        _windows(ranking),
        _prior_window(ranking),
        shown_line,
    ]


def write_csv(selected: pd.DataFrame, path, columns: list[str] = REPORT_COLUMNS) -> Path:
    """Write the selection as UTF-8 CSV, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(target):
        selected[columns].to_csv(target, index=False, encoding="utf-8")

    _replace(path, write)
    return path


def write_full_results(
    pairs: pd.DataFrame,
    qualifying: pd.DataFrame,
    closes: pd.DataFrame,
    out,
    columns: list[str],
    meta: dict,
) -> dict[str, Path]:
    """Write what a scan leaves besides its top rows: every tested pair in
    ranking order, flagged `qualifying` when the run's filters kept it
    (`<stem>.all.csv`), the closes the scan used (`<stem>.closes.csv`) and its
    settings (`<stem>.meta.json`, written last: a reader that finds it can
    count on the other files being complete). Returns the four paths."""
    out = Path(out)
    table = pairs.copy()
    table["qualifying"] = table.index.isin(qualifying.index)
    everything = table[[c for c in columns if c != "rank"] + ["qualifying"]]
    paths = {
        "top": out,
        "all": out.with_suffix(".all.csv"),
        "closes": out.with_suffix(".closes.csv"),
        "meta": out.with_suffix(".meta.json"),
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    def write_all(target):
        everything.to_csv(target, index=False, encoding="utf-8")

    def write_closes(target):
        closes.to_csv(target, index_label="Date")

    def write_meta(target):
        described = {
            **meta,
            "files": {name: path.name for name, path in paths.items() if name != "meta"},
        }
        target.write_text(json.dumps(described, indent=2, default=str) + "\n", encoding="utf-8")

    _replace(paths["all"], write_all)
    _replace(paths["closes"], write_closes)
    _replace(paths["meta"], write_meta)
    return paths


REPLACE_ATTEMPTS = 5  # a browser or a server may hold the file for a moment (Windows refuses to swap it then)


def _replace(path: Path, write) -> None:
    """Write through a temporary file and swap it in, so nothing ever reads a
    half-written scan."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        write(temporary)
        for attempt in range(REPLACE_ATTEMPTS):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(0.2 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def _render(headers: list[str], rows: list[list[str]], legend: str, left=frozenset(_TICKER_COLUMNS)) -> str:
    widths = [max(len(h), *(len(row[c]) for row in rows)) for c, h in enumerate(headers)]
    lines = [
        _justify(headers, widths, left),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend(_justify(row, widths, left) for row in rows)
    lines.append("")
    lines.append(legend)
    return "\n".join(lines)


def _windows(ranking) -> str:
    return (
        f"Ranking window: {ranking.window_start:%Y-%m-%d} to {ranking.window_end:%Y-%m-%d} "
        f"({ranking.window_returns} daily returns)"
    )


def _prior_window(ranking) -> str:
    if ranking.prior_start is None:
        return "Prior window for stab: none, not enough history"
    shorter = (
        ", shorter than the ranking window"
        if ranking.prior_returns < ranking.window_returns
        else ""
    )
    return (
        f"Prior window for stab: {ranking.prior_start:%Y-%m-%d} to "
        f"{ranking.prior_end:%Y-%m-%d} ({ranking.prior_returns} daily returns{shorter})"
    )


def _justify(fields: list[str], widths: list[int], left=frozenset(_TICKER_COLUMNS)) -> str:
    return "  ".join(
        field.ljust(width) if column in left else field.rjust(width)
        for column, (field, width) in enumerate(zip(fields, widths))
    )


def _signed(value, digits: int) -> str:
    return "n/a" if pd.isna(value) else f"{value:+.{digits}f}"


def _robust(pearson, rank) -> str:
    """Signed robust strength: the weaker of the two, with the sign they share;
    no sign when there is none (0 on a sign clash)."""
    if pd.isna(pearson) or pd.isna(rank):
        return "n/a"
    value = float(np.sign(pearson)) * float(lagged.strength_of(pearson, rank))
    return f"{value:+.3f}" if value else "0.000"


def _count(value: float) -> str:
    return f"{value:,.0f}" if value >= 10 else f"{value:.1f}"


def _percent(value) -> str:
    return "n/a" if pd.isna(value) else f"{value:+.1%}"


def _p_value(value) -> str:
    if pd.isna(value):
        return "n/a"
    if value == 0:
        return "0"
    return f"{value:.1e}" if value < 1e-3 else f"{value:.3f}"


def _yes_no(value) -> str:
    return "yes" if bool(value) else "no"
