"""The backtest engine: what a book's positions pay, what they cost, and how
the result is measured. The rules are `docs/backtest-protocol.md`.

A book is long/short with fixed size. A selected pair that is fully on is
long one unit of one stock and short one unit of the other. A book of N
pairs has N units on each side, which is its capital: a stock's weight is
at most 1/N of it, and every figure here is a return on that capital.
"""

from dataclasses import dataclass, field
from math import sqrt

import numpy as np
import pandas as pd

from . import formation, history

OPEN, CLOSE = 0, 1
Point = tuple[int, int]  # a session's open or close: (index among a book's days d_0..d_T, OPEN or CLOSE)
EXECUTIONS = ("close", "open")
HEDGES = ("none", "spy", "universe")
TRADING_DAYS = 252
COST_BPS = 10.0  # per unit of change in a stock's net position
HEDGE_COST_BPS = 1.0  # per unit of change in the hedge
BORROW_RATE = 0.005  # a year on short notional held overnight
PERIODS = {"whole": (None, None), "2010-2017": (2010, 2017), "2018-2026": (2018, 2026), "2019-2026": (2019, 2026)}
FIGURES = (
    "overnight",
    "intraday",
    "hedge_overnight",
    "hedge_intraday",
    "cost",
    "borrow",
    "turnover",
    "hedge_turnover",
    "gross_exposure",
    "net_exposure",
    "hedge_units",
)


@dataclass(frozen=True)
class Hedge:
    """What one unit of a hedge instrument earns over a session: from the
    close before to its open, from its open to its close, and from its open
    to its close for a unit that was held over the night, whose value the
    night has already changed."""

    overnight: np.ndarray  # (T,)
    intraday: np.ndarray  # (T,)
    carried: np.ndarray  # (T,)


@dataclass(frozen=True)
class Month:
    """The sessions d_1..d_T after a book's formation close d_0, and what a
    position can earn in them: `overnight[t]` is close(d_t) -> open(d_{t+1}),
    `intraday[t]` is open -> close of d_{t+1})."""

    days: pd.DatetimeIndex
    overnight: np.ndarray  # (T, stocks)
    intraday: np.ndarray  # (T, stocks)
    spy: Hedge
    universe: Hedge  # the book's stocks at equal weight
    cash: np.ndarray  # (T,), close(d_t) -> close(d_{t+1})
    nights: np.ndarray  # (T,), calendar days from close(d_t) to close(d_{t+1})


def month_of(source: history.History, book: formation.Book) -> Month:
    """A book's trading month, from the frozen history. A stock that stops
    trading inside the month is held at its last price: nothing after it."""
    sessions = book.traded.insert(0, book.formed_on)
    close = source.close.loc[sessions, book.tickers].ffill().to_numpy(dtype=float)
    opening = source.open.loc[sessions, book.tickers].to_numpy(dtype=float)
    opening = np.where(np.isnan(opening), close, opening)
    spy_close = source.close.loc[sessions, history.BENCHMARK].to_numpy(dtype=float)
    spy_open = source.open.loc[sessions, history.BENCHMARK].to_numpy(dtype=float)
    cash = source.close.loc[sessions, history.CASH].to_numpy(dtype=float)
    overnight = opening[1:] / close[:-1] - 1.0
    intraday = close[1:] / opening[1:] - 1.0
    spy_overnight = spy_open[1:] / spy_close[:-1] - 1.0
    spy_intraday = spy_close[1:] / spy_open[1:] - 1.0
    nights = np.array([(sessions[t + 1] - sessions[t]).days for t in range(len(sessions) - 1)], dtype=float)
    return Month(
        days=book.traded,
        overnight=overnight,
        intraday=intraday,
        spy=Hedge(spy_overnight, spy_intraday, (1.0 + spy_overnight) * spy_intraday),
        universe=Hedge(
            overnight.mean(axis=1), intraday.mean(axis=1), ((1.0 + overnight) * intraday).mean(axis=1)
        ),
        cash=cash[1:] / cash[:-1] - 1.0,
        nights=nights,
    )


@dataclass
class Plan:
    """What one book holds, and when it changes, in pair units per stock.

    An event says what the net position of every stock is right after a
    point; an interval says what is held from one point to the next. The
    engine charges an event for the change from what was held just before,
    so a position that continues, within a month or across a month-end, is
    not charged again."""

    events: list[tuple[Point, np.ndarray]] = field(default_factory=list)
    intervals: list[tuple[Point, Point, np.ndarray]] = field(default_factory=list)


def one_day(decided: np.ndarray, execution: str) -> Plan:
    """The plan of a one-day strategy: row t of `decided` is the position
    taken from the signal at the close of d_t. Under "close" it is held from
    that close to the next; under "open" it is entered at the next open and
    exited at that close, so the book is flat overnight."""

    def plan_close(rows: np.ndarray) -> Plan:
        plan = Plan()
        for t, weights in enumerate(rows):
            plan.events.append(((t, CLOSE), weights))
            plan.intervals.append(((t, CLOSE), (t + 1, CLOSE), weights))
        return plan

    def plan_open(rows: np.ndarray) -> Plan:
        plan = Plan()
        for t, weights in enumerate(rows):
            plan.events.append(((t + 1, OPEN), weights))
            plan.intervals.append(((t + 1, OPEN), (t + 1, CLOSE), weights))
            plan.events.append(((t + 1, CLOSE), np.zeros_like(weights)))
        return plan

    if execution not in EXECUTIONS:
        raise ValueError(f"unknown execution: {execution}")
    rows = np.asarray(decided, dtype=float)
    return plan_close(rows) if execution == "close" else plan_open(rows)


class _Held:
    """What is held right now, carried from book to book in the order they
    trade: each stock's net position in pair units, by ticker, and the
    hedge units. A stock with no position is not listed."""

    def __init__(self) -> None:
        self.stocks: dict[str, float] = {}
        self.hedge = 0.0


def _session(point: Point) -> int:
    """The row (0 = d_1) a point's costs belong to: the close of d_0 is charged to d_1."""
    return max(point[0], 1) - 1


def nothing_held() -> _Held:
    """Nothing held yet: what a run's first book is measured against."""
    return _Held()


def run_book(
    book: formation.Book, month: Month, plan: Plan, hedge: str, size: int, cost_bps: float, held: _Held
) -> dict[str, np.ndarray]:
    """One book's daily figures, as returns on the book's capital. `held` is
    updated in place: it must be the book before's last position."""
    if hedge not in HEDGES:
        raise ValueError(f"unknown hedge: {hedge}")
    betas = {"spy": book.beta, "universe": book.beta_universe}.get(hedge)
    instrument = {"spy": month.spy, "universe": month.universe}.get(hedge)
    scale = 1.0 / size  # a pair unit, as a share of the book
    figure = {name: np.zeros(len(month.days)) for name in FIGURES}
    names = book.tickers
    known = set(names)
    previous = None  # the row of the event before, in this book's order of stocks
    hedged = held.hedge  # the hedge units of the event before

    for point, row in plan.events:
        if previous is None:  # the book's first event, against what the book before left: by ticker, whatever each book's order
            carried = np.array([held.stocks.get(ticker, 0.0) for ticker in names])
            outside = sum(abs(left) for ticker, left in held.stocks.items() if ticker not in known)
            change = np.abs(row - carried).sum() + outside
        else:
            change = np.abs(row - previous).sum()
        units = -(row @ betas) if betas is not None else 0.0
        cost = cost_bps / 1e4 * change
        if betas is not None:
            cost += HEDGE_COST_BPS / 1e4 * abs(units - hedged)
        figure["cost"][_session(point)] += cost * scale
        figure["turnover"][_session(point)] += change * scale
        if betas is not None:
            figure["hedge_turnover"][_session(point)] += abs(units - hedged) * scale
        previous, hedged = row, units
    if previous is not None:
        held.stocks = {ticker: float(left) for ticker, left in zip(names, previous) if left != 0.0}
        held.hedge = hedged

    for start, end, row in plan.intervals:
        units = -(row @ betas) if betas is not None else 0.0
        short = scale * (np.maximum(-row, 0.0).sum() + max(-units, 0.0)) * BORROW_RATE / 365.0
        for day in range(start[0], end[0] + 1):
            slept = day >= 1 and start <= (day - 1, CLOSE)  # held over the night into this session
            awake = day >= 1 and start <= (day, OPEN) and end >= (day, CLOSE)  # held through this session
            if not (slept or awake):
                continue
            t = day - 1
            if slept:
                figure["overnight"][t] += scale * (row @ month.overnight[t])
                if betas is not None:
                    figure["hedge_overnight"][t] += scale * units * instrument.overnight[t]
                figure["borrow"][t] += short * month.nights[t]
            if awake:
                after = row * (1.0 + month.overnight[t]) if slept else row
                figure["intraday"][t] += scale * (after @ month.intraday[t])
                if betas is not None:
                    figure["hedge_intraday"][t] += scale * units * (
                        instrument.carried[t] if slept else instrument.intraday[t]
                    )
                figure["gross_exposure"][t] += scale * np.abs(row).sum()
                figure["net_exposure"][t] += scale * row.sum()
                figure["hedge_units"][t] += scale * units
    return figure


def book_frame(figure: dict[str, np.ndarray], month: Month) -> pd.DataFrame:
    """One book's rows of the daily table."""
    return pd.DataFrame({**figure, "cash": month.cash}, index=month.days)


def finish(frames: list[pd.DataFrame], held: _Held, size: int, cost_bps: float) -> pd.DataFrame:
    """The daily table of the books run so far, in the order they trade. A
    position still held when the data ends is charged its exit."""
    daily = pd.concat(frames)
    scale = 1.0 / size
    stocks = sum(abs(left) for left in held.stocks.values())
    daily.iloc[-1, daily.columns.get_loc("cost")] += (cost_bps / 1e4 * stocks + HEDGE_COST_BPS / 1e4 * abs(held.hedge)) * scale
    daily.iloc[-1, daily.columns.get_loc("turnover")] += stocks * scale
    daily.iloc[-1, daily.columns.get_loc("hedge_turnover")] += abs(held.hedge) * scale
    daily["gross"] = daily["overnight"] + daily["intraday"]
    daily["hedge"] = daily["hedge_overnight"] + daily["hedge_intraday"]
    daily["excess"] = daily["gross"] + daily["hedge"] - daily["cost"] - daily["borrow"]
    daily["total"] = (1.0 + daily["excess"]) * (1.0 + daily["cash"]) - 1.0
    return daily


def simulate(
    books: list[tuple[formation.Book, Month, Plan]], hedge: str, size: int, cost_bps: float = COST_BPS
) -> pd.DataFrame:
    """Books run in the order they trade: daily figures, one row a session."""
    held, frames = _Held(), []
    for book, month, plan in books:
        frames.append(book_frame(run_book(book, month, plan, hedge, size, cost_bps, held), month))
    return finish(frames, held, size, cost_bps)


def automatic_lag(count: int) -> int:
    """Newey and West's automatic lag: the whole part of 4(n/100)^(2/9)."""
    return int(np.floor(4.0 * (count / 100.0) ** (2.0 / 9.0)))


def newey_west_t(values, lag: int | None = None) -> float:
    """t-statistic of the mean, with a Newey-West (Bartlett) standard error.
    The lag is Newey and West's automatic one unless `lag` is given."""
    values = np.asarray(values, dtype=float)
    count = len(values)
    if count < 3 or not np.isfinite(values).all():
        return float("nan")
    lag = automatic_lag(count) if lag is None else lag
    mean = values.mean()
    off = values - mean
    variance = off @ off / count
    for step in range(1, min(lag, count - 1) + 1):
        variance += 2.0 * (1.0 - step / (lag + 1.0)) * (off[step:] @ off[:-step]) / count
    if variance <= 0.0:
        return float("nan")
    return float(mean / sqrt(variance / count))


def _wealth_drawdown(returns: np.ndarray) -> float:
    """The worst fall of one unit of wealth from a peak it had reached."""
    wealth = np.cumprod(1.0 + returns)
    return float((wealth / np.maximum.accumulate(wealth) - 1.0).min())


def measures(daily: pd.DataFrame, spy: pd.Series | None = None) -> dict[str, float]:
    """A fund's figures for one run of daily rows (`excess`, `total`, the
    exposures): returns a year above cash and in all, volatility, Sharpe with
    its 95% interval, the Newey-West t-statistic, the worst drawdown, and
    what the book held. `spy`, if given, is SPY's daily excess return on the
    same sessions, for the realised beta and correlation."""
    excess = daily["excess"].to_numpy(dtype=float)
    count = len(excess)
    if count < 2:
        return {name: float("nan") for name in MEASURES}
    years = count / TRADING_DAYS
    mean = excess.mean()
    deviation = excess.std(ddof=1)
    sharpe = mean / deviation * sqrt(TRADING_DAYS) if deviation > 0.0 else float("nan")
    # The standard error of a Sharpe is written for one period, sqrt((1 + S^2/2) / n): in a year's units S^2 is 252 times smaller
    error = sqrt((1.0 + sharpe * sharpe / (2.0 * TRADING_DAYS)) / years) if np.isfinite(sharpe) else float("nan")
    total = daily["total"].to_numpy(dtype=float)
    months = pd.Series(excess, index=daily.index).groupby(daily.index.to_period("M")).sum()

    def summed(name: str) -> float:  # what the book paid or traded, a year
        return float(daily[name].sum() / years) if name in daily else float("nan")

    def averaged(name: str) -> float:  # what the book held, on an average session
        return float(daily[name].mean()) if name in daily else float("nan")

    def break_even() -> float:  # the cost a unit of stock-position change that would leave nothing above cash
        columns = {"gross", "hedge", "borrow", "turnover", "hedge_turnover"}
        if not columns <= set(daily.columns) or daily["turnover"].sum() <= 0.0:
            return float("nan")
        earned = daily["gross"] + daily["hedge"] - daily["borrow"] - HEDGE_COST_BPS / 1e4 * daily["hedge_turnover"]
        return float(1e4 * earned.sum() / daily["turnover"].sum())

    with np.errstate(invalid="ignore", divide="ignore"):
        result = {
            "days": count,
            "years": years,
            "excess_year": np.prod(1.0 + excess) ** (1.0 / years) - 1.0,
            "total_year": np.prod(1.0 + total) ** (1.0 / years) - 1.0,
            "mean_year": mean * TRADING_DAYS,
            "volatility": deviation * sqrt(TRADING_DAYS),
            "sharpe": sharpe,
            "sharpe_low": sharpe - 1.96 * error,
            "sharpe_high": sharpe + 1.96 * error,
            "t_stat": newey_west_t(excess),
            "drawdown": _wealth_drawdown(total),
            "hit_rate": (excess > 0.0).sum() / (excess != 0.0).sum(),
            "positive_months": (months > 0.0).sum() / max(len(months), 1),
            "cost_year": summed("cost"),
            "borrow_year": summed("borrow"),
            "turnover_year": summed("turnover"),
            "overnight_year": summed("overnight"),
            "intraday_year": summed("intraday"),
            "breakeven_bps": break_even(),
            "gross_exposure": averaged("gross_exposure"),
            "net_exposure": averaged("net_exposure"),
            "hedge_units": averaged("hedge_units"),
            "beta_spy": float("nan"),
            "correlation_spy": float("nan"),
        }
    if spy is not None:
        market = spy.reindex(daily.index).to_numpy(dtype=float)
        if np.isfinite(market).all() and excess.std() > 0.0:
            result["beta_spy"] = float(np.cov(excess, market, ddof=1)[0, 1] / market.var(ddof=1))
            result["correlation_spy"] = float(np.corrcoef(excess, market)[0, 1])
    return {name: float(value) for name, value in result.items()}


MEASURES = (
    "days",
    "years",
    "excess_year",
    "total_year",
    "mean_year",
    "volatility",
    "sharpe",
    "sharpe_low",
    "sharpe_high",
    "t_stat",
    "drawdown",
    "hit_rate",
    "positive_months",
    "cost_year",
    "borrow_year",
    "turnover_year",
    "overnight_year",
    "intraday_year",
    "breakeven_bps",
    "gross_exposure",
    "net_exposure",
    "hedge_units",
    "beta_spy",
    "correlation_spy",
)


def by_period(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """A run's daily rows cut into the protocol's periods, by session year."""
    years = daily.index.year
    cuts = {}
    for name, (low, high) in PERIODS.items():
        keep = np.ones(len(daily), dtype=bool)
        if low is not None:
            keep &= years >= low
        if high is not None:
            keep &= years <= high
        cuts[name] = daily[keep]
    return cuts


def benchmark(source: history.History) -> pd.DataFrame:
    """SPY's daily total return and the cash rate, one row a session, over
    the whole history: `excess` is SPY above cash."""
    close = source.close[[history.BENCHMARK, history.CASH]]
    daily = pd.DataFrame(
        {
            "total": close[history.BENCHMARK].pct_change(),
            "cash": close[history.CASH].pct_change(),
        }
    ).dropna()
    daily["excess"] = daily["total"] - daily["cash"]
    return daily
