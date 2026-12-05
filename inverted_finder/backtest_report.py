"""Terminal tables and CSV files for a backtest: a strategy's figures by
period and hedge, beside SPY, the equal-weight universe and cash.

ASCII only, as the scan tables are, so the output survives a cp1252 Windows
console.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, report

TITLE = {"delayed": "Delayed pairs", "inverse": "Inverse pairs", "pairs": "The pairs rule"}
ROWS = (("none", "unhedged"), ("spy", "hedged with SPY"), ("universe", "hedged with the equal-weight universe"))
PERIOD_TITLE = {
    "whole": "whole period",
    "2010-2017": "2010-2017",
    "2018-2026": "2018-2026",
    "2019-2026": "2019-2026",
}
HEADERS = [
    "", "above cash", "in all", "vol", "Sharpe", "95% int.", "NW t", "drawdown",
    "turnover", "break-even", "night", "day", "net",
]
COLUMNS = (  # the measure behind each column, and how it is shown
    ("excess_year", "pct"), ("total_year", "pct"), ("volatility", "num"), ("sharpe", "num"),
    (None, "interval"), ("t_stat", "num"), ("drawdown", "pct"), ("turnover_year", "times"),
    ("breakeven_bps", "bps"), ("overnight_year", "pct"), ("intraday_year", "pct"), ("net_exposure", "pct"),
)
REFERENCE = {"excess_year", "total_year", "volatility", "sharpe", "t_stat", "drawdown"}  # what SPY and cash also have
LEGEND = (
    "above cash, in all, night, day: return a year, compound, on the book's capital; night and day are "
    "the gross parts of it, close to open and open to close, before any cost\n"
    "vol: of the daily returns above cash | Sharpe: their annualised mean over their standard deviation, "
    "with its 95% interval | NW t: Newey-West t-statistic of the mean\n"
    "drawdown: worst fall of wealth including cash | turnover: units of position changed a year for one "
    "of capital | break-even: cost a unit of change that would leave nothing above cash, in bps\n"
    "net: average net exposure before hedging | SPY, the equal-weight universe and cash are shown for "
    "reference: no turnover, no parts"
)
LIMITS = (
    "Survivors only, so long-side returns are flattered and spreads that never closed are missing; "
    "daily bars; no borrow availability, taxes or market impact beyond the fixed cost; the verdict "
    "covers this universe, these rules and this period. Nothing here is automated for live trading: "
    "results are statistics, not advice."
)


def _cell(value, kind: str) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    if kind == "pct":
        return f"{value:+.1%}"
    if kind == "num":
        return f"{value:.2f}"
    if kind == "times":
        return f"{value:.1f}x"
    return f"{value:+.1f}"  # bps


def _row(label: str, figures: dict, book: bool) -> list[str]:
    cells = [label]
    for name, kind in COLUMNS:
        if kind == "interval":
            low, high = figures.get("sharpe_low"), figures.get("sharpe_high")
            cells.append("n/a" if low is None or pd.isna(low) else f"[{low:.2f}, {high:.2f}]")
        else:
            cells.append(_cell(figures.get(name) if book or name in REFERENCE else None, kind))
    return cells


def format_result(result, chosen) -> str:
    """The whole report of one run, as text."""
    measures = result.measures()
    first = result.daily[next(iter(result.daily))]
    setting = result.setting
    lines = [
        f"{TITLE[result.strategy]}: at most {setting['n']} pairs a book, threshold {setting['threshold']:g} sigma, "
        f"{setting['execution']} execution, {setting['cost_bps']:g} bps a unit of change",
        f"History {chosen.source.path.name}, frozen {chosen.source.frozen_on}: {len(result.books)} books. "
        "Protocol: docs/backtest-protocol.md",
    ]
    for period in backtest.PERIODS:
        cut = backtest.by_period(first)[period]
        if cut.empty:
            continue  # a history too short for that period
        lines.append("")
        lines.append(f"== {PERIOD_TITLE[period]}: {cut.index[0]:%Y-%m-%d} to {cut.index[-1]:%Y-%m-%d} ==")
        rows = [_row(label, measures.loc[hedge, period], True) for hedge, label in ROWS if hedge in result.daily]
        for label, frame in (("SPY", chosen.spy), ("equal-weight universe", chosen.equal_weight)):
            rows.append(_row(label, backtest.measures(frame.reindex(cut.index)), False))  # the run's own sessions
        cash = chosen.spy["cash"].reindex(cut.index).to_numpy()
        in_all = np.prod(1.0 + cash) ** (backtest.TRADING_DAYS / len(cash)) - 1.0
        rows.append(_row("cash (BIL)", {"total_year": in_all}, False))
        lines.append(report._render(HEADERS, rows, LEGEND, left={0}))
    counts = result.pairs_a_month()
    lines.append("")
    lines.append(
        f"Pairs a month: {counts.mean():.1f} on average, fewest {int(counts.min())} "
        f"(formed {counts.idxmin():%Y-%m-%d}), most {int(counts.max())}"
    )
    if len(result.pairs) and "realised" in result.pairs:
        lines.extend(_formation_against_realised(result))
    lines.extend(["", "Limits: " + LIMITS])
    return "\n".join(lines)


def _formation_against_realised(result) -> list[str]:
    """Formation strength beside what the next month showed, all together and by rank."""
    pairs = result.pairs.dropna(subset=["realised"])
    quarter = np.ceil(pairs["rank"] / result.setting["n"] * 4).clip(1, 4).astype(int)
    lines = [
        "",
        "Formation strength against the correlation the next month showed, at the pair's lag and in the "
        "direction the formation found (a positive number: the link held):",
        f"  {len(pairs)} pairs: formation median {pairs['strength'].median():.3f}, realised median "
        f"{pairs['realised'].median():+.3f}; realised above 0.2 for {(pairs['realised'] > 0.2).mean():.0%} "
        f"of the pairs, below -0.2 for {(pairs['realised'] < -0.2).mean():.0%}",
    ]
    for group, name in zip((1, 2, 3, 4), ("strongest quarter", "second quarter", "third quarter", "weakest quarter")):
        part = pairs[quarter == group]
        lines.append(
            f"  {name} by rank: formation median {part['strength'].median():.3f}, realised median "
            f"{part['realised'].median():+.3f} ({len(part)} pairs)"
        )
    return lines


def write(result, stem) -> list[Path]:
    """Three CSV files under `stem`: the measures, a month a row, a selected pair a row."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    measures = result.measures()
    measures.index.names = ["hedge", "period"]
    paths = [stem.with_name(f"{stem.name}_{part}.csv") for part in ("measures", "months", "pairs")]
    measures.reset_index().to_csv(paths[0], index=False)

    rows = []
    for hedge, daily in result.daily.items():
        for book, count in zip(result.books, result.pairs_a_month()):
            part = daily.loc[book.traded]
            rows.append(
                {
                    "hedge": hedge,
                    "formed_on": book.formed_on,
                    "traded_from": part.index[0],
                    "traded_to": part.index[-1],
                    "pairs": int(count),
                    "excess": np.prod(1.0 + part["excess"].to_numpy()) - 1.0,
                    "total": np.prod(1.0 + part["total"].to_numpy()) - 1.0,
                    "gross": part["gross"].sum(),
                    "hedge_pnl": part["hedge"].sum(),
                    "cost": part["cost"].sum(),
                    "borrow": part["borrow"].sum(),
                }
            )
    pd.DataFrame(rows).to_csv(paths[1], index=False)
    result.pairs.to_csv(paths[2], index=False)
    return paths
