"""Terminal table and CSV export for selected inverse pairs.

The table is ASCII only, so it survives a cp1252 Windows console. The CSV
keeps the canonical column names and full-precision values.
"""

from pathlib import Path

import pandas as pd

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


def format_table(selected: pd.DataFrame, recent: int) -> str:
    """Aligned ASCII table: a header, a legend, then one row per pair."""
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
    widths = [max(len(h), *(len(row[c]) for row in rows)) for c, h in enumerate(headers)]
    lines = [
        _justify(headers, widths),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend(_justify(row, widths) for row in rows)
    lines.append("")
    lines.append(_LEGEND)
    return "\n".join(lines)


def summary_lines(
    ranking: PairRanking,
    selected: pd.DataFrame,
    qualifying: int,
    out_path=None,
) -> list[str]:
    """Footer: what was tested, the Sidak bar, the windows, and what is shown."""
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
    if ranking.prior_start is None:
        prior = "Prior window for stab: none, not enough history"
    else:
        shorter = (
            f", shorter than the ranking window"
            if ranking.prior_returns < ranking.window_returns
            else ""
        )
        prior = (
            f"Prior window for stab: {ranking.prior_start:%Y-%m-%d} to "
            f"{ranking.prior_end:%Y-%m-%d} ({ranking.prior_returns} daily returns{shorter})"
        )
    median = "n/a" if pd.isna(ranking.median_corr) else f"{ranking.median_corr:+.3f}"
    shown = f"Showing {len(selected):,} of {qualifying:,} qualifying pairs"
    if out_path is not None:
        shown += f"; CSV written to {out_path}"
    return [
        tested,
        f"Median pairwise correlation: {median}; negative: {(pairs['corr'] < 0).sum():,}; "
        f"stable: {int(pairs['stable'].sum()):,}",
        sidak,
        f"Ranking window: {ranking.window_start:%Y-%m-%d} to {ranking.window_end:%Y-%m-%d} "
        f"({ranking.window_returns} daily returns)",
        prior,
        shown,
    ]


def write_csv(selected: pd.DataFrame, path) -> Path:
    """Write the selection as UTF-8 CSV, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    selected[REPORT_COLUMNS].to_csv(path, index=False, encoding="utf-8")
    return path


def _justify(fields: list[str], widths: list[int]) -> str:
    return "  ".join(
        field.ljust(width) if column in _TICKER_COLUMNS else field.rjust(width)
        for column, (field, width) in enumerate(zip(fields, widths))
    )


def _signed(value, digits: int) -> str:
    return "n/a" if pd.isna(value) else f"{value:+.{digits}f}"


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
