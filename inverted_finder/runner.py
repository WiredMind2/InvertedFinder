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
    equal_weight = pd.DataFrame({"cash": cash, "excess": universe}, index=days)
    equal_weight["total"] = (1.0 + equal_weight["excess"]) * (1.0 + cash) - 1.0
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
