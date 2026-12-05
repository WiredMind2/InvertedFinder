"""What the strategies of `docs/backtest-protocol.md` hold, day by day, in
pair units on a book's stocks.

A one-day strategy returns one row a decision: row t is what the book holds
after the signal taken at the close of d_t, and `backtest.one_day` turns the
rows into a plan for an execution. Every signal uses prices up to that
close and nothing later.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import backtest, formation, history

STRATEGIES = ("delayed", "inverse", "pairs")
PAIR_COLUMNS = ["rank", "first", "second", "lag", "strength", "correlation", "rank_strength"]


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
    """Form every book of the protocol's period; a few seconds for two hundred of them."""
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
    threshold: float = 1.0,
    execution: str = "open",
    cost_bps: float = backtest.COST_BPS,
    hedges=backtest.HEDGES,
    picks: list[pd.DataFrame] | None = None,
) -> Result:
    """One strategy at one setting over a library. `picks` replaces the
    strongest pairs book by book (the random books of the protocol)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")
    if strategy != "delayed":
        raise NotImplementedError(f"{strategy}: not built yet")
    if execution not in backtest.EXECUTIONS:
        raise ValueError(f"unknown execution: {execution}")
    selected = chosen.picks(strategy, n) if picks is None else picks
    held = [
        delayed(book, month, pairs, threshold)
        for book, month, pairs in zip(chosen.books, chosen.months, selected)
    ]
    plans = [backtest.one_day(each.rows, execution) for each in held]
    tables = [each.pairs.assign(formed_on=book.formed_on) for each, book in zip(held, chosen.books) if len(each.pairs)]
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=[*PAIR_COLUMNS, "realised", "formed_on"])
    books = list(zip(chosen.books, chosen.months, plans))
    daily = {hedge: backtest.simulate(books, hedge, n, cost_bps) for hedge in hedges}
    setting = {"n": n, "threshold": threshold, "execution": execution, "cost_bps": cost_bps}
    return Result(strategy, setting, table, chosen.books, daily, chosen.spy)


@dataclass(frozen=True)
class Held:
    """What a strategy holds in one book, and what the report lists a pair."""

    rows: np.ndarray  # (sessions, stocks) in pair units; row t is held after the close of d_t
    pairs: pd.DataFrame  # the selected pairs, with what they realised


def history_of(book: formation.Book, month: backtest.Month) -> np.ndarray:
    """Close-to-close returns of every stock from `formation.MAX_LAG`
    sessions before the formation close to the end of the trading month."""
    traded = (1.0 + month.overnight) * (1.0 + month.intraday) - 1.0
    return np.vstack([book.returns.to_numpy(dtype=float)[-formation.MAX_LAG :], traded])


def delayed(book: formation.Book, month: backtest.Month, pairs: pd.DataFrame, threshold: float) -> Held:
    """Strategy 1. For each selected pair the follower is long one unit when
    the leader's return `lag` sessions earlier, taken in the direction the
    formation found and measured in the leader's formation volatility, is
    above `threshold`; short one unit when it is below minus `threshold`;
    nothing in between.

    `realised` is the correlation the pair showed over the trading month at
    its own lag and in the direction the formation found: what the next
    month gave, beside the strength it was chosen for."""
    history = history_of(book, month)
    sessions = len(month.days)
    place = {ticker: i for i, ticker in enumerate(book.tickers)}
    rows = np.zeros((sessions, len(book.tickers)))
    realised = []
    for pair in pairs.itertuples(index=False):
        leader, follower, lag = place[pair.first], place[pair.second], int(pair.lag)
        earlier = history[len(history) - sessions - lag : -lag, leader]
        signal = np.sign(pair.correlation) * earlier / book.vol[leader]
        rows[:, follower] = np.where(signal > threshold, 1.0, np.where(signal < -threshold, -1.0, 0.0))
        realised.append(float(np.sign(pair.correlation) * np.corrcoef(earlier, history[-sessions:, follower])[0, 1]))
    return Held(rows, pairs.assign(realised=realised))
