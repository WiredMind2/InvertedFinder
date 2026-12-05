"""What the strategies of `docs/backtest-protocol.md` hold, day by day, in
pair units on a book's stocks.

A one-day strategy returns one row a decision: row t is what the book holds
after the signal taken at the close of d_t, and `backtest.one_day` turns the
rows into a plan for an execution. Every signal uses prices up to that
close and nothing later. `runner.py` runs them over the books of a history.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import backtest, formation

STRATEGIES = ("delayed", "inverse", "pairs")
RULES = ("autocorrelation", "reversal", "continuation")  # the inverse strategy's direction rules; the first is the headline
HEADLINE_RULE = "autocorrelation"
PAIR_COLUMNS = ["rank", "first", "second", "lag", "strength", "correlation", "rank_strength"]
EXTRAS = {  # what each strategy adds to a selected pair's row
    "delayed": ["realised"],
    "inverse": ["autocorrelation", "direction", "realised", "realised_autocorrelation"],
    "pairs": [],
}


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
