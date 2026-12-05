"""Break one rule of `inverted_finder/backtest.py` at a time, by rewriting a
line of its source, and check that a test notices each break.

    python tests/mutations/backtest_mutations.py

Exit status 0 when every break is noticed.
"""
import sys
from pathlib import Path

import _runner
import test_backtest

PATH = _runner.ROOT / "inverted_finder" / "backtest.py"

BREAKS = {
    "close: intraday ignores the night's move": (
        "after = row * (1.0 + month.overnight[t]) if slept else row",
        "after = row",
    ),
    "close: no overnight part": (
        'figure["overnight"][t] += scale * (row @ month.overnight[t])',
        'figure["overnight"][t] += 0.0',
    ),
    "costs: a book's first event charged on the position, not its change": (
        "            change = np.abs(row - carried).sum() + outside",
        "            change = np.abs(row).sum() + outside",
    ),
    "costs: the events after charged on the position, not its change": (
        "            change = np.abs(row - previous).sum()",
        "            change = np.abs(row).sum()",
    ),
    "costs: what the book before held forgotten": (
        "            carried = np.array([held.stocks.get(ticker, 0.0) for ticker in names])",
        "            carried = np.zeros(len(names))",
    ),
    "costs: a stock the book cannot trade closed for free": (
        "            change = np.abs(row - carried).sum() + outside",
        "            change = np.abs(row - carried).sum()",
    ),
    "costs: what a book holds not carried into the book after it": (
        "        held.stocks = {ticker: float(left) for ticker, left in zip(names, previous) if left != 0.0}",
        "        held.stocks = {}",
    ),
    "costs: the hedge not carried from book to book": (
        "        held.hedge = hedged",
        "        held.hedge = 0.0",
    ),
    "costs: the hedge's change measured against the event before the book, every time": (
        "        previous, hedged = row, units",
        "        previous = row",
    ),
    "costs: the exit at the end of the data is free": (
        'daily.iloc[-1, daily.columns.get_loc("cost")] += (cost_bps / 1e4 * stocks + HEDGE_COST_BPS / 1e4 * abs(held.hedge)) * scale',
        "pass",
    ),
    "costs: the hedge's change is free": (
        "cost += HEDGE_COST_BPS / 1e4 * abs(units - hedged)",
        "pass",
    ),
    "costs: a book's entry lands on its last session, not its first": (
        "return max(point[0], 1) - 1",
        "return point[0]",
    ),
    "open: the one-day position is not closed at the close": (
        'plan.events.append(((t + 1, CLOSE), np.zeros_like(weights)))',
        "pass",
    ),
    "hedge: the wrong sign": (
        "units = -(row @ betas) if betas is not None else 0.0",
        "units = (row @ betas) if betas is not None else 0.0",
    ),
    "hedge: SPY's betas for the equal-weight hedge": (
        '"universe": book.beta_universe}.get(hedge)',
        '"universe": book.beta}.get(hedge)',
    ),
    "hedge: the equal-weight portfolio compounded on averages": (
        "((1.0 + overnight) * intraday).mean(axis=1)",
        "(1.0 + overnight.mean(axis=1)) * intraday.mean(axis=1)",
    ),
    "hedge: held overnight, the hedge earns the from-open part": (
        "instrument.carried[t] if slept else instrument.intraday[t]",
        "instrument.intraday[t]",
    ),
    "borrow: the hedge's short is free": (
        "short = scale * (np.maximum(-row, 0.0).sum() + max(-units, 0.0))",
        "short = scale * (np.maximum(-row, 0.0).sum() + 0.0)",
    ),
    "borrow: one night a session, weekends forgotten": (
        'figure["borrow"][t] += short * month.nights[t]',
        'figure["borrow"][t] += short',
    ),
    "borrow: charged on the long side": (
        "np.maximum(-row, 0.0).sum()",
        "np.maximum(row, 0.0).sum()",
    ),
    "size: a pair unit is the whole book": (
        "scale = 1.0 / size  # a pair unit, as a share of the book",
        "scale = 1.0",
    ),
    "prices: a stock that stops trading keeps missing closes": (
        'close = source.close.loc[sessions, book.tickers].ffill().to_numpy(dtype=float)',
        'close = source.close.loc[sessions, book.tickers].to_numpy(dtype=float)',
    ),
    "prices: a missing open stays missing": (
        "opening = np.where(np.isnan(opening), close, opening)",
        "opening = opening",
    ),
    "measures: Sharpe interval without its own Sharpe": (
        "error = sqrt((1.0 + sharpe * sharpe / (2.0 * TRADING_DAYS)) / years)",
        "error = sqrt(1.0 / years)",
    ),
    "measures: the annualised Sharpe in the one-period formula": (
        "error = sqrt((1.0 + sharpe * sharpe / (2.0 * TRADING_DAYS)) / years)",
        "error = sqrt((1.0 + sharpe * sharpe / 2.0) / years)",
    ),
    "measures: Newey-West without its automatic lag": (
        "return int(np.floor(4.0 * (count / 100.0) ** (2.0 / 9.0)))",
        "return 0",
    ),
    "measures: Newey-West's lag rounded up": (
        "return int(np.floor(4.0 * (count / 100.0) ** (2.0 / 9.0)))",
        "return int(np.ceil(4.0 * (count / 100.0) ** (2.0 / 9.0)))",
    ),
    "intervals: a night never paid": (
        "slept = day >= 1 and start <= (day - 1, CLOSE)",
        "slept = False",
    ),
    "intervals: held through the session a position is left at an open": (
        "awake = day >= 1 and start <= (day, OPEN) and end >= (day, CLOSE)",
        "awake = day >= 1 and start <= (day, OPEN)",
    ),
    "measures: Newey-West without the Bartlett taper": (
        "variance += 2.0 * (1.0 - step / (lag + 1.0)) * (off[step:] @ off[:-step]) / count",
        "variance += 2.0 * (off[step:] @ off[:-step]) / count",
    ),
    "measures: drawdown of the return above cash, not of wealth": (
        '"drawdown": _wealth_drawdown(total)',
        '"drawdown": _wealth_drawdown(excess)',
    ),
    "measures: the arithmetic mean as the return a year": (
        '"excess_year": np.prod(1.0 + excess) ** (1.0 / years) - 1.0',
        '"excess_year": mean * TRADING_DAYS',
    ),
    "measures: volatility with ddof 0": (
        "deviation = excess.std(ddof=1)",
        "deviation = excess.std(ddof=0)",
    ),
}

if __name__ == "__main__":
    sys.exit(1 if _runner.check(test_backtest, "backtest", BREAKS, PATH, "inverted_finder") else 0)
