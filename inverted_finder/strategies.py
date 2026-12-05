"""What the strategies of `docs/backtest-protocol.md` hold, day by day, in
pair units on a book's stocks.

A one-day strategy returns one row a decision: row t is what the book holds
after the signal taken at the close of d_t, and `backtest.one_day` turns the
rows into a plan for an execution. Every signal uses prices up to that
close and nothing later. `runner.py` runs them over the books of a history.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import backtest, formation

STRATEGIES = ("delayed", "inverse", "pairs")
RULES = ("autocorrelation", "reversal", "continuation")  # the inverse strategy's direction rules; the first is the headline
HEADLINE_RULE = "autocorrelation"
ENTRY = {"delayed": 1.0, "inverse": 1.0, "pairs": 2.0}  # sigma a signal must pass: a threshold for the one-day strategies, an entry for the pairs rule
PAIR_COLUMNS = ["rank", "first", "second", "lag", "strength", "correlation", "rank_strength"]
EXTRAS = {  # what each strategy adds to a selected pair's row
    "delayed": ["realised"],
    "inverse": ["autocorrelation", "direction", "realised", "realised_autocorrelation"],
    "pairs": ["realised", "entries", "exits", "sessions", "at_end"],
}


@dataclass(frozen=True)
class Held:
    """What a strategy holds in one book, and what the report lists a pair."""

    rows: np.ndarray  # (sessions, stocks) in pair units; row t is held after the close of d_t
    pairs: pd.DataFrame  # the selected pairs, with what they realised
    carried: dict = field(default_factory=dict)  # pairs rule: (first, second) -> units held at the book's last close, for the next book


def history_of(book: formation.Book, month: backtest.Month) -> np.ndarray:
    """Close-to-close returns of every stock from `formation.MAX_LAG`
    sessions before the formation close to the end of the trading month."""
    traded = (1.0 + month.overnight) * (1.0 + month.intraday) - 1.0
    return np.vstack([book.returns.to_numpy(dtype=float)[-formation.MAX_LAG :], traded])


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Pearson correlation; NaN, without a warning, when either side never moves."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.corrcoef(left, right)[0, 1])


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
        realised.append(np.sign(pair.correlation) * _correlation(earlier, history[-sessions:, follower]))
    return Held(rows, pairs.assign(realised=realised))


def inverse(
    book: formation.Book, month: backtest.Month, pairs: pd.DataFrame, threshold: float, rule: str = HEADLINE_RULE
) -> Held:
    """Strategy 2. g is the first stock's return less the second's, each in
    units of its formation volatility; a decision taken at a close uses g of
    the session just closed. Above `threshold` in size, the pair is traded
    for the next session, one unit long and one short.

    Reversal expects the relative move to undo itself: after a positive g the
    first stock is short and the second long. Continuation expects it to
    carry on: the other way. The autocorrelation rule takes, pair by pair,
    reversal when the lag-1 autocorrelation of g over the formation window
    is negative and continuation otherwise.

    The pair's row also carries that autocorrelation, the direction the rule
    took for it, the same-day correlation the next month showed (counted in
    the direction the formation found, so positive means it stayed inverse)
    and the lag-1 autocorrelation of g the next month showed."""
    if rule not in RULES:
        raise ValueError(f"unknown rule: {rule}")
    history = history_of(book, month)
    sessions = len(month.days)
    place = {ticker: i for i, ticker in enumerate(book.tickers)}
    window = book.returns.to_numpy(dtype=float)
    rows = np.zeros((sessions, len(book.tickers)))
    extra = {name: [] for name in EXTRAS["inverse"]}
    for pair in pairs.itertuples(index=False):
        first, second = place[pair.first], place[pair.second]
        over = history[:, first] / book.vol[first] - history[:, second] / book.vol[second]
        just_closed = over[len(over) - sessions - 1 : -1]
        in_window = window[:, first] / book.vol[first] - window[:, second] / book.vol[second]
        autocorrelation = _correlation(in_window[:-1], in_window[1:])
        if rule == "autocorrelation":
            chosen = "reversal" if autocorrelation < 0 else "continuation"
        else:
            chosen = rule
        way = -1.0 if chosen == "reversal" else 1.0
        with np.errstate(invalid="ignore"):
            signal = np.where(np.abs(just_closed) > threshold, np.sign(just_closed), 0.0)
        rows[:, first] = way * signal
        rows[:, second] = -way * signal
        through = over[-(sessions + 1) :]  # from the formation close's g: the month's pairs of sessions
        extra["autocorrelation"].append(autocorrelation)
        extra["direction"].append(chosen)
        extra["realised"].append(np.sign(pair.correlation) * _correlation(history[-sessions:, first], history[-sessions:, second]))
        extra["realised_autocorrelation"].append(_correlation(through[:-1], through[1:]))
    return Held(rows, pairs.assign(**extra))


def _after(state: float, read: float, entry: float) -> float:
    """The pairs rule at one close: beyond `entry` sigmas, not at it. A
    spread that cannot be read (no variation in its window) changes nothing."""
    if (state > 0.0 and read >= 0.0) or (state < 0.0 and read <= 0.0):
        state = 0.0  # back through its mean
    if state == 0.0:
        if read < -entry:
            return 1.0  # the first stock is the lower one: long it, short the second
        if read > entry:
            return -1.0
    return state


def pairs_rule(
    book: formation.Book, month: backtest.Month, pairs: pd.DataFrame, entry: float, before: Held | None = None
) -> Held:
    """Strategy 3. A pair's spread is the first stock's close less the
    second's, each divided by its own mean close over the formation window;
    its mean over the window is zero, and `sigma` is its sample standard
    deviation there. Read at every close from the formation close on: beyond
    `entry` sigmas the pair is opened long the lower stock and short the
    higher, and it is closed when the spread comes back through zero. A
    spread that crosses to the other side at the same close reopens the
    pair there.

    Every close is read once. A book reads from its formation close to the
    close before its last session and hands on what it then holds
    (`carried`, in units of the pair); the next book reads that last close
    as its own formation close. `before` is the book before: a pair selected
    again goes on holding what it held, and one that is not is closed where
    this book's plan starts.

    A pair's row also carries the same-day correlation the next month showed,
    how many times the rule opened it and closed it, over how many sessions
    it held it, and whether it was held at the book's last close."""
    if entry < 0:
        raise ValueError("the entry cannot be below zero")
    traded = (1.0 + month.overnight) * (1.0 + month.intraday) - 1.0
    history = np.vstack([book.returns.to_numpy(dtype=float), traded])
    sessions = len(month.days)
    place = {ticker: i for i, ticker in enumerate(book.tickers)}
    closes = np.cumprod(1.0 + history, axis=0)  # the window's closes, then d_1..d_T; the last of the window is d_0
    window = len(book.returns)
    rows = np.zeros((sessions, len(book.tickers)))
    held = {}  # what this book hands on: only pairs it still holds
    earlier = {} if before is None else before.carried
    extra = {name: [] for name in EXTRAS["pairs"]}
    for pair in pairs.itertuples(index=False):
        first, second = place[pair.first], place[pair.second]
        key = (pair.first, pair.second)
        with np.errstate(invalid="ignore", divide="ignore"):
            spread = closes[:, first] / closes[:window, first].mean() - closes[:, second] / closes[:window, second].mean()
            z = spread / spread[:window].std(ddof=1)
        state, entries, exits = earlier.get(key, 0.0), 0, 0
        for t in range(sessions):  # the formation close, then the closes of d_1..d_(T-1)
            was, state = state, _after(state, z[window - 1 + t], entry)
            entries += was == 0.0 and state != 0.0
            exits += was != 0.0 and state == 0.0
            rows[t, first], rows[t, second] = state, -state
        if state != 0.0:
            held[key] = state
        extra["realised"].append(_correlation(history[-sessions:, first], history[-sessions:, second]))
        extra["entries"].append(entries)
        extra["exits"].append(exits)
        extra["sessions"].append(int((rows[:, first] != 0.0).sum()))
        extra["at_end"].append("open" if key in held else "closed")
    return Held(rows, pairs.assign(**extra), held)


def pairs_plan(book: formation.Book, month: backtest.Month, held: Held, before: Held | None, execution: str) -> backtest.Plan:
    """The plan of the pairs rule in one book. Under "close" a position
    decided at a close is held from it. Under "open" it is entered at the
    next open and held open to open until the day after its exit signal, in
    one interval a pair for as long as it holds, so that a day slept into is
    paid on what the night made the position worth. What the book before
    still held is closed at the first open unless this book holds the same
    pair on with the same units: then its last night is the start of that
    holding, and otherwise it earns that night alone, whatever its stocks
    do in a new pair. A stock this book cannot trade is closed there without
    its night: a stock that stops trading earns nothing after."""
    sessions = len(month.days)
    plan = backtest.Plan()
    if execution == "close":
        for t, row in enumerate(held.rows):
            plan.events.append(((t, backtest.CLOSE), row))
            plan.intervals.append(((t, backtest.CLOSE), (t + 1, backtest.CLOSE), row))
        return plan
    place = {ticker: i for i, ticker in enumerate(book.tickers)}
    going = {  # what this book holds at its first read, pair by pair
        (pair.first, pair.second): held.rows[0, place[pair.first]] for pair in held.pairs.itertuples(index=False)
    }
    carried, kept = np.zeros(len(book.tickers)), np.zeros(len(book.tickers))
    for (first, second), way in ({} if before is None else before.carried).items():
        if first in place and second in place:
            carried[place[first]] += way
            carried[place[second]] -= way
            if going.get((first, second)) == way:  # the same pair goes on the same way: over the night from the formation close
                kept[place[first]], kept[place[second]] = way, -way
    if (carried - kept).any():
        plan.intervals.append(((0, backtest.CLOSE), (1, backtest.OPEN), carried - kept))
    for t, row in enumerate(held.rows):
        plan.events.append(((t + 1, backtest.OPEN), row))
    for pair in held.pairs.itertuples(index=False):
        first, second = place[pair.first], place[pair.second]
        state, t = held.rows[:, first], 0
        while t < sessions:
            if state[t] == 0.0:
                t += 1
                continue
            stop = t
            while stop + 1 < sessions and state[stop + 1] == state[t]:
                stop += 1
            row = np.zeros(len(book.tickers))
            row[first], row[second] = state[t], -state[t]
            start = (0, backtest.CLOSE) if t == 0 and kept[first] != 0.0 else (t + 1, backtest.OPEN)
            end = (stop + 2, backtest.OPEN) if stop + 1 < sessions else (sessions, backtest.CLOSE)
            plan.intervals.append((start, end, row))
            t = stop + 1
    return plan


def pairs_books(books, months, picks, entry: float, execution: str) -> tuple[list[Held], list[backtest.Plan]]:
    """The pairs rule over consecutive books, each told what the one before
    still held: what every book held, and its plan."""
    before, held, plans = None, [], []
    for book, month, pairs in zip(books, months, picks):
        current = pairs_rule(book, month, pairs, entry, before)
        held.append(current)
        plans.append(pairs_plan(book, month, current, before, execution))
        before = current
    return held, plans
