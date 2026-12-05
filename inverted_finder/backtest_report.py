"""Terminal tables and CSV files for a backtest: a strategy's figures by
period and hedge, beside SPY, the equal-weight universe and cash.

ASCII only, as the scan tables are, so the output survives a cp1252 Windows
console.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, formation, report, strategies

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
HEADLINE_NOTE = (
    f"The protocol's verdict is for this rule: the {strategies.HEADLINE_RULE} rule is the headline of "
    "the inverse strategy."
)
REPORTED_NOTE = (
    "Reported without a verdict: for this strategy the protocol's verdict is for the "
    f"{strategies.HEADLINE_RULE} rule."
)
FILES = ("measures", "months", "pairs")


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
    rule = setting.get("rule")
    named = f"{TITLE[result.strategy]}{', ' + rule + ' rule' if rule else ''}"
    signal = (
        f"entries beyond {setting['threshold']:g} formation standard deviations of the spread, pairs above a "
        f"{formation.SAME_ISSUER:g} correlation left out"
        if result.strategy == "pairs"
        else f"threshold {setting['threshold']:g} sigma"
    )
    lines = [
        f"{named}: at most {setting['n']} pairs a book, {signal}, "
        f"{setting['execution']} execution, {setting['cost_bps']:g} bps a unit of change",
        f"History {chosen.source.path.name}, frozen {chosen.source.frozen_on}: {len(result.books)} books. "
        "Protocol: docs/backtest-protocol.md",
    ]
    if rule:
        lines.append(HEADLINE_NOTE if rule == strategies.HEADLINE_RULE else REPORTED_NOTE)
    periods = [period for period in backtest.PERIODS if not backtest.by_period(first)[period].empty]
    for period in periods:
        cut = backtest.by_period(first)[period]
        lines.append("")
        lines.append(f"== {PERIOD_TITLE[period]}: {cut.index[0]:%Y-%m-%d} to {cut.index[-1]:%Y-%m-%d} ==")
        rows = [_row(label, measures.loc[hedge, period], True) for hedge, label in ROWS if hedge in result.daily]
        for label, frame in (("SPY", chosen.spy), ("equal-weight universe", chosen.equal_weight)):
            rows.append(_row(label, backtest.measures(frame.reindex(cut.index)), False))  # the run's own sessions
        cash = chosen.spy["cash"].reindex(cut.index).to_numpy()
        in_all = np.prod(1.0 + cash) ** (backtest.TRADING_DAYS / len(cash)) - 1.0
        rows.append(_row("cash (BIL)", {"total_year": in_all}, False))
        lines.append(report._render(HEADERS, rows, LEGEND if period == periods[-1] else "", left={0}))
    counts = result.pairs_a_month()
    lines.append("")
    lines.append(
        f"Pairs a month: {counts.mean():.1f} on average, fewest {int(counts.min())} "
        f"(formed {counts.idxmin():%Y-%m-%d}), most {int(counts.max())}"
    )
    if len(result.pairs):
        summary = {"delayed": _delayed_summary, "inverse": _inverse_summary, "pairs": _pairs_summary}[result.strategy]
        lines.extend(summary(result))
    lines.extend(["", "Limits: " + LIMITS])
    return "\n".join(lines)


def _delayed_summary(result) -> list[str]:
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


def _inverse_summary(result) -> list[str]:
    """The same-day link kept or not, the autocorrelation of the relative return
    in its window and the next month, and the median formation correlation and
    the share of negative pairs by year: a book of the N most negative pairs
    holds the least positive ones in the months with fewer negative pairs."""
    pairs = result.pairs
    known = pairs.dropna(subset=["realised"])
    window, after = pairs["autocorrelation"], pairs["realised_autocorrelation"]
    both = pairs[window.notna() & after.notna()]
    lines = [
        "",
        "Formation correlation against the correlation the next month showed on the day, counted in the "
        "direction the formation found (a positive number: the pair stayed inverse):",
        f"  {len(known)} pairs: formation median {known['correlation'].median():+.3f}, realised median "
        f"{known['realised'].median():+.3f}; stayed inverse (above 0) for {(known['realised'] > 0).mean():.0%} "
        f"of the pairs",
        "",
        "The lag-1 autocorrelation of the pair's relative return (the first stock's less the second's, "
        "each in units of its formation volatility):",
        f"  in the formation window: median {window.median():+.3f}; the next month: median "
        f"{after.median():+.3f}; the same sign for {(np.sign(both['autocorrelation']) == np.sign(both['realised_autocorrelation'])).mean():.0%} "
        f"of {len(both)} pairs",
    ]
    if result.setting.get("rule") == strategies.HEADLINE_RULE:
        lines.append(
            f"  under the {strategies.HEADLINE_RULE} rule: reversal for {(pairs['direction'] == 'reversal').mean():.0%} "
            f"of the pairs, continuation for {(pairs['direction'] == 'continuation').mean():.0%}"
        )
    by_year = pairs.groupby(pairs["formed_on"].dt.year)
    negative = (pairs["correlation"] < 0).mean()
    lines.append("")
    lines.append(
        f"{negative:.1%} of the {len(pairs)} selected pairs had a negative formation correlation. The others are the "
        f"least positive pairs: in those months fewer than {result.setting['n']} negative pairs could be picked."
    )
    lines.append(
        "Formation correlation of the selected pairs by the year they were formed: the median, then the share negative:"
    )
    years = list(by_year["correlation"].median().index)
    for start in range(0, len(years), 8):
        chunk = years[start : start + 8]
        lines.append("  " + "  ".join(f"{year:>7d}" for year in chunk))
        lines.append("  " + "  ".join(f"{by_year['correlation'].median()[year]:>+7.3f}" for year in chunk))
        lines.append("  " + "  ".join(f"{(by_year.get_group(year)['correlation'] < 0).mean():>7.0%}" for year in chunk))
    return lines


def _pairs_summary(result) -> list[str]:
    """The same-day link kept or not, and what the rule did: its entries, the
    sessions it held, and what became of the positions held at a month-end."""
    pairs = result.pairs
    known = pairs.dropna(subset=["realised"])
    by_book = pairs.groupby("formed_on")
    selected = by_book.size()
    pair_sessions = sum(len(book.traded) * int(selected.get(book.formed_on, 0)) for book in result.books)
    chosen = {formed: set(zip(part["first"], part["second"])) for formed, part in by_book}
    order = sorted(chosen)
    later = dict(zip(order[:-1], order[1:]))
    held_now = pairs[pairs["at_end"] == "open"]
    rows = list(held_now.itertuples())
    again = [row.formed_on in later and (row.first, row.second) in chosen[later[row.formed_on]] for row in rows]
    went_on, shut = sum(again), sum(row.formed_on in later for row in rows) - sum(again)
    at_end = pairs["at_end"]
    return [
        "",
        "Formation correlation against the correlation the next month showed on the day:",
        f"  {len(known)} pairs: formation median {known['correlation'].median():.3f}, realised median "
        f"{known['realised'].median():+.3f}; realised above 0.2 for {(known['realised'] > 0.2).mean():.0%} "
        f"of the pairs, below -0.2 for {(known['realised'] < -0.2).mean():.0%}",
        "",
        "What the rule did:",
        f"  {int(pairs['entries'].sum())} entries in {len(pairs)} pair-months; a position held on "
        f"{pairs['sessions'].sum() / pair_sessions:.0%} of the pair-sessions",
        f"  held at the last close of their book: {(at_end == 'open').mean():.0%} of the pair-months",
        f"  of those: carried into the next book, the pair selected again: {went_on}; closed where the next "
        f"book starts, not selected again: {shut}; still held when the data ended: {len(held_now) - went_on - shut}",
    ]


def write(results, stem) -> list[Path]:
    """Three CSV files under `stem`: the measures, a month a row, a selected
    pair a row. One run or several (the inverse strategy's rules) stack in
    the same files, each row saying which strategy, setting and rule it is."""
    results = [results] if hasattr(results, "measures") else list(results)
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_name(f"{stem.name}_{name}.csv") for name in FILES]

    measured = []
    for result in results:
        table = result.measures()
        table.index.names = ["hedge", "period"]
        measured.append(table.reset_index().assign(**_setting(result)))
    pd.concat(measured, ignore_index=True).to_csv(paths[0], index=False)

    rows = []
    for result in results:
        counts = result.pairs_a_month()
        for hedge, daily in result.daily.items():
            for book, count in zip(result.books, counts):
                part = daily.loc[book.traded]
                rows.append(
                    {
                        **_setting(result),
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

    listed = []
    for result in results:
        listed.append(result.pairs.assign(strategy=result.strategy, rule=result.setting.get("rule", "")))
    pd.concat(listed, ignore_index=True).to_csv(paths[2], index=False)
    return paths


def _setting(result) -> dict:
    """The columns that say which run a row belongs to."""
    setting = result.setting
    return {
        "strategy": result.strategy,
        "rule": setting.get("rule", ""),
        "n": setting["n"],
        "threshold": setting["threshold"],
        "execution": setting["execution"],
        "cost_bps": setting["cost_bps"],
    }


VERDICT_HEADERS = [
    "", "SPY hedge", "universe hedge", "lower Sharpe", "random 98.3%", "sector 98.3%", "SPY", "guard", "verdict",
]
VERDICT_LEGEND = (
    "SPY hedge, universe hedge, lower Sharpe: the book's Sharpe above cash hedged with each instrument, and the "
    "lower of the two, which is judged\nrandom 98.3%, sector 98.3%: the 98.3rd percentile of that lower Sharpe over "
    "the random books and over the sector-matched books, both run through the same engine\nSPY: SPY's own Sharpe "
    "above cash over the run's sessions | guard: the lower Sharpe strictly above both percentiles"
)
HEDGE_NAME = {"spy": "SPY", "universe": "the equal-weight universe"}


def format_verdict(verdicts: pd.DataFrame) -> str:
    """The protocol's verdict on each headline book, as text: one table, then
    what is left of each book after SPY and the sectors and what it adds to a
    holding of SPY. `verdicts` is `assessment.assess`'s first table."""
    counts = sorted(set(verdicts[["random_books", "sector_books"]].to_numpy().ravel()))
    books = " and ".join(f"{count:,} book{'' if count == 1 else 's'}" for count in counts) + " a band"
    rows = [
        [
            TITLE[row.strategy],
            _cell(row.sharpe_spy, "num"),
            _cell(row.sharpe_universe, "num"),
            _cell(row.lower, "num"),
            _cell(row.random_limit, "num"),
            _cell(row.sector_limit, "num"),
            _cell(row.spy_sharpe, "num"),
            "yes" if row.guard else "no",
            row.verdict,
        ]
        for row in verdicts.itertuples(index=False)
    ]
    first = verdicts.iloc[0]
    lines = [
        "",
        f"== The verdict: each headline book, traded from {first['traded_from']} to {first['traded_to']}, "
        f"against {books} of each of the protocol's two bands ==",
    ]
    lines.append(report._render(VERDICT_HEADERS, rows, VERDICT_LEGEND, left={0}))
    for row in verdicts.itertuples(index=False):
        if row.random_without_sharpe or row.sector_without_sharpe:
            lines += [
                "",
                f"{TITLE[row.strategy]}: {row.random_without_sharpe:,} of the random band's draws and "
                f"{row.sector_without_sharpe:,} of the sector-matched band's have no Sharpe, and are left out of them.",
            ]
        lines += [
            "",
            f"{TITLE[row.strategy]}: after SPY and the sectors, {_cell(row.alpha_spy, 'pct')} a year hedged with SPY "
            f"(NW t {_cell(row.alpha_t_spy, 'num')}), {_cell(row.alpha_universe, 'pct')} hedged with the equal-weight "
            f"universe (NW t {_cell(row.alpha_t_universe, 'num')})",
            f"  its lower variant is the one hedged with {HEDGE_NAME[row.lower_hedge]}. SPY alone over the run: Sharpe "
            f"{_cell(row.spy_sharpe, 'num')}, {row.spy_wealth:.2f} times the money; SPY plus the book's excess return: "
            f"Sharpe {_cell(row.with_book_sharpe, 'num')}, {_cell(row.with_book_wealth, 'num')} times. The book's "
            f"excess return: {_cell(row.first_half, 'pct')} over the first half of the run, "
            f"{_cell(row.second_half, 'pct')} over the second",
            f"  A random book turns over {row.random_turnover:.1f}x a year (the median), a sector-matched one "
            f"{row.sector_turnover:.1f}x.",
        ]
    lines += [
        "",
        f"Beside the bands, over the same sessions: SPY's Sharpe {_cell(first['spy_sharpe'], 'num')}, the "
        f"equal-weight universe's {_cell(first['universe_sharpe'], 'num')}.",
    ]
    return "\n".join(lines)


def write_frames(frames: dict[str, pd.DataFrame], stem) -> list[Path]:
    """One CSV file a frame, under `stem`: the grid, the bands, the verdict."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_name(f"{stem.name}_{name}.csv") for name in frames]
    for path, frame in zip(paths, frames.values()):
        frame.to_csv(path, index=False)
    return paths
