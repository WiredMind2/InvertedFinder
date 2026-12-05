"""Run the strategies over the books of one frozen history: the library
that forms the books once, a run at one setting, and the three direction
rules of the inverse strategy.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import backtest, formation, history, strategies


@dataclass
class Library:
    """The books of one frozen history, formed once, with their months, so
    that any number of strategies and settings can run over them."""

    source: history.History
    books: list[formation.Book]
    months: list[backtest.Month]
    spy: pd.DataFrame  # SPY a session: total, cash, excess
    equal_weight: pd.DataFrame  # the eligible stocks at equal weight, close to close, rebalanced daily
    ranked: dict = field(default_factory=dict, repr=False)

    def picks(self, mode: str, n: int) -> list[pd.DataFrame]:
        """Each book's n strongest pairs of a mode, ranked once however many runs ask."""
        if (mode, n) not in self.ranked:
            self.ranked[mode, n] = [formation.select(book, mode, n) for book in self.books]
        return self.ranked[mode, n]


def library(
    source: history.History, first=formation.FIRST_BOOK, last=formation.LAST_BOOK
) -> Library:
    """Form every book of the protocol's period: half a minute for two hundred of them."""
    books = list(formation.books(source, first, last))
    months = [backtest.month_of(source, book) for book in books]
    nothing = np.array([])
    universe = np.concatenate([month.universe.overnight + month.universe.carried for month in months]) if months else nothing
    cash = np.concatenate([month.cash for month in months]) if months else nothing
    days = pd.DatetimeIndex([day for month in months for day in month.days])
    equal_weight = pd.DataFrame({"cash": cash, "total": universe}, index=days)
    equal_weight["excess"] = equal_weight["total"] - cash  # above cash, as SPY's frame is
    return Library(source, books, months, backtest.benchmark(source), equal_weight[["total", "cash", "excess"]])


@dataclass
class Result:
    """One strategy over a library's books at one setting: what it held,
    and its daily figures under each hedge."""

    strategy: str
    setting: dict
    pairs: pd.DataFrame  # every book's selected pairs, with what each realised
    books: list[formation.Book]
    daily: dict[str, pd.DataFrame]  # by hedge
    spy: pd.DataFrame

    def pairs_a_month(self) -> pd.Series:
        """How many pairs each book held, by the month-end it was formed on."""
        formed = [book.formed_on for book in self.books]
        counts = self.pairs.groupby("formed_on").size() if len(self.pairs) else pd.Series(dtype=int)
        return pd.Series(counts.reindex(formed, fill_value=0).to_numpy(dtype=int), index=pd.DatetimeIndex(formed))

    def measures(self) -> pd.DataFrame:
        """Every hedge's figures for every period: a row a hedge and period."""
        rows = {
            (hedge, period): backtest.measures(cut, spy=self.spy["excess"])
            for hedge, daily in self.daily.items()
            for period, cut in backtest.by_period(daily).items()
        }
        return pd.DataFrame(rows).T[list(backtest.MEASURES)]


def run(
    chosen: Library,
    strategy: str,
    n: int = 25,
    threshold: float | None = None,
    execution: str = "open",
    cost_bps: float = backtest.COST_BPS,
    hedges=backtest.HEDGES,
    picks: list[pd.DataFrame] | None = None,
    rule: str = strategies.HEADLINE_RULE,
) -> Result:
    """One strategy at one setting over a library. `threshold` is the signal
    threshold, the entry for the pairs rule, and each strategy's own unless
    given; `picks` replaces the strongest pairs book by book (the random
    books of the protocol); `rule` is the inverse strategy's direction rule."""
    if strategy not in strategies.STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")
    threshold = strategies.ENTRY[strategy] if threshold is None else threshold
    if threshold < 0:
        raise ValueError("the threshold cannot be below zero")
    if execution not in backtest.EXECUTIONS:
        raise ValueError(f"unknown execution: {execution}")
    if rule not in strategies.RULES:
        raise ValueError(f"unknown rule: {rule}")
    selected = chosen.picks(strategy, n) if picks is None else picks
    if strategy == "pairs":
        held, plans = strategies.pairs_books(chosen.books, chosen.months, selected, threshold, execution)
    else:
        held = [
            strategies.inverse(book, month, pairs, threshold, rule) if strategy == "inverse"
            else strategies.delayed(book, month, pairs, threshold)
            for book, month, pairs in zip(chosen.books, chosen.months, selected)
        ]
        plans = [backtest.one_day(each.rows, execution) for each in held]
    tables = [each.pairs.assign(formed_on=book.formed_on) for each, book in zip(held, chosen.books) if len(each.pairs)]
    columns = [*strategies.PAIR_COLUMNS, *strategies.EXTRAS[strategy], "formed_on"]
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=columns)
    books = list(zip(chosen.books, chosen.months, plans))
    daily = {hedge: backtest.simulate(books, hedge, n, cost_bps) for hedge in hedges}
    setting = {"n": n, "threshold": threshold, "execution": execution, "cost_bps": cost_bps}
    if strategy == "inverse":
        setting["rule"] = rule
    return Result(strategy, setting, table, chosen.books, daily, chosen.spy)


def rules(chosen: Library, **setting) -> dict[str, Result]:
    """The inverse strategy under its three direction rules, the headline first."""
    return {rule: run(chosen, "inverse", rule=rule, **setting) for rule in strategies.RULES}


HEADLINE = {"n": 25, "execution": "open", "cost_bps": backtest.COST_BPS}
GRID_N = (10, 25, 50)
GRID_THRESHOLD = {"delayed": (0.0, 1.0), "inverse": (0.0, 1.0), "pairs": (1.0, 2.0)}


def headline(strategy: str) -> dict:
    """The protocol's headline setting of a strategy: 25 pairs, the open
    execution, 10 bps and its own signal threshold."""
    return {**HEADLINE, "threshold": strategies.ENTRY[strategy]}


def settings(strategy: str) -> list[dict]:
    """The protocol's grid for a strategy: every N, threshold, execution and
    cost, the headline first."""
    grid = [
        {"n": n, "threshold": threshold, "execution": execution, "cost_bps": cost_bps}
        for n in GRID_N
        for threshold in GRID_THRESHOLD[strategy]
        for execution in backtest.EXECUTIONS
        for cost_bps in (0.0, backtest.COST_BPS)
    ]
    return sorted(grid, key=lambda setting: setting != headline(strategy))


def grid(chosen: Library, names=None) -> pd.DataFrame:
    """Every setting of the grid run over a library: a row a setting and a
    hedge, for the whole period, each strategy's headline first. There is no
    verdict in it: the protocol's is for the headline, in `assessment`."""
    rows = []
    for name in list(names) if names is not None else list(strategies.STRATEGIES):
        first = headline(name)
        for setting in settings(name):
            whole = run(chosen, name, **setting).measures().xs("whole", level=1)  # the levels: hedge, period
            for hedge, figures in whole.iterrows():
                rows.append({"strategy": name, **setting, "headline": setting == first, "hedge": hedge, **figures.to_dict()})
    return pd.DataFrame(rows)
