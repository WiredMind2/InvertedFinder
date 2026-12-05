"""What the protocol judges a headline book on beyond its own figures: the
market and sector factors it could be carrying, what it adds to a holding of
the S&P 500, and the verdict under the protocol's rule."""

import numpy as np
import pandas as pd

from . import backtest, baselines, history, runner, strategies

BEATS = "beats the S&P 500 at equal risk"
IMPROVES = "improves an S&P 500 holding"
NOTHING = "no evidence that it adds value"


def factors(source: history.History) -> pd.DataFrame:
    """SPY's return and each sector's, above cash, one row a session, over
    the frozen history. A sector's is the equal-weight return of its stocks
    that had joined the index by the session before and traded in the session."""
    close = source.close
    stocks = [ticker for ticker in close.columns if ticker not in (history.BENCHMARK, history.CASH)]
    members = source.members.reindex(stocks)
    values = close[stocks].pct_change().to_numpy(dtype=float)[1:]
    joined = members["joined"].to_numpy(dtype="datetime64[ns]")
    eligible = (close.index.to_numpy()[:-1][:, None] > joined[None, :]) & np.isfinite(values)
    cash = close[history.CASH].pct_change().to_numpy(dtype=float)[1:]
    columns = {"SPY": close[history.BENCHMARK].pct_change().to_numpy(dtype=float)[1:] - cash}
    sector = members["sector"]
    for name in sorted(set(sector.dropna())):  # a stock whose sector is not known is in no sector's mean
        mine = (sector == name).to_numpy()
        count = eligible[:, mine].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            columns[name] = np.where(count > 0, np.where(eligible[:, mine], values[:, mine], 0.0).sum(axis=1) / count - cash, np.nan)
    return pd.DataFrame(columns, index=close.index[1:])


def factor_check(excess: pd.Series, factors: pd.DataFrame) -> dict[str, float]:
    """The return a year left to a book after SPY and the sectors: the
    intercept of its daily excess return on the factors', over the sessions
    they share, with a Newey-West t-statistic for its being zero. With no
    factor the intercept is the mean and its t the engine's own."""
    frame = pd.DataFrame({"book": excess}).join(factors, how="inner").dropna()
    y = frame["book"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(frame)), frame[list(factors.columns)].to_numpy(dtype=float)])
    count = len(y)
    if count < 3:
        return {"alpha_year": float("nan"), "alpha_t": float("nan")}
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    errors = y - design @ coefficients
    moment = design * errors[:, None]
    meat = moment.T @ moment
    lag = min(backtest.automatic_lag(count), count - 1)
    for step in range(1, lag + 1):
        cross = moment[step:].T @ moment[:-step]
        meat += (1.0 - step / (lag + 1.0)) * (cross + cross.T)
    bread = np.linalg.inv(design.T @ design)
    variance = float((bread @ meat @ bread)[0, 0])
    alpha = float(coefficients[0])
    error = np.sqrt(variance) if variance > 0.0 else float("nan")
    return {"alpha_year": alpha * backtest.TRADING_DAYS, "alpha_t": alpha / error if np.isfinite(error) else float("nan")}


def overlay(excess: pd.Series, spy: pd.DataFrame) -> dict[str, float]:
    """SPY with the book's excess return added at weight 1, against SPY alone,
    over the book's sessions: the Sharpe above cash, the wealth at the end,
    and the book's excess return over each half of the sessions."""
    total = spy["total"].reindex(excess.index).to_numpy(dtype=float)
    market = spy["excess"].reindex(excess.index).to_numpy(dtype=float)
    book = excess.to_numpy(dtype=float)

    def sharpe(values: np.ndarray) -> float:
        deviation = values.std(ddof=1)
        return float(values.mean() / deviation * np.sqrt(backtest.TRADING_DAYS)) if deviation > 0.0 else float("nan")

    half = len(book) // 2
    return {
        "spy_sharpe": sharpe(market),
        "sharpe": sharpe(market + book),
        "spy_wealth": float(np.prod(1.0 + total)),
        "wealth": float(np.prod(1.0 + total + book)),
        "first_half": float(np.prod(1.0 + book[:half]) - 1.0),
        "second_half": float(np.prod(1.0 + book[half:]) - 1.0),
    }


def verdict(sharpes: dict[str, float], limits: dict[str, float], spy_sharpe: float, added: dict[str, float]) -> dict:
    """The protocol's verdict on one headline book, on the lower Sharpe of its
    two hedges. The guard: above the 98.3rd percentile of both bands. Then
    above SPY's Sharpe: it beats the index at equal risk. Otherwise, if SPY
    plus the book ends with a higher Sharpe and a higher wealth than SPY
    alone, the book's excess return being positive in both halves: it improves
    a holding. Anything else: no evidence that it adds value."""
    lower = float(np.min([sharpes[hedge] for hedge in baselines.HEDGES]))  # as the bands' statistic: a missing Sharpe is none
    guard = all(lower > limits[name] for name in baselines.BANDS)  # and nothing is above a missing Sharpe
    if not guard:
        finding = NOTHING
    elif lower > spy_sharpe:
        finding = BEATS
    elif (
        added["sharpe"] > added["spy_sharpe"] and added["wealth"] > added["spy_wealth"]
        and added["first_half"] > 0.0 and added["second_half"] > 0.0
    ):
        finding = IMPROVES
    else:
        finding = NOTHING
    return {"lower": lower, "guard": guard, "verdict": finding}


def sharpes(daily: dict) -> dict[str, float]:
    """A book's Sharpe above cash under each hedge."""
    return {hedge: backtest.measures(daily[hedge])["sharpe"] for hedge in baselines.HEDGES}


def lower_variant(found: dict[str, float]) -> str:
    """The hedge that gave a book its lower Sharpe: SPY's when the two are
    equal, and when one is missing."""
    return "universe" if found["universe"] < found["spy"] else "spy"


def one_band(chosen, result, name: str, draws: int, workers: int | None) -> pd.DataFrame:
    """One band of one headline book: `draws` random books over its own period
    and at its own N, execution and cost, each with its Sharpe under both
    hedges."""
    setting = {key: result.setting[key] for key in ("n", "execution", "cost_bps")}
    first, last = (f"{book.formed_on:%Y-%m}" for book in (result.books[0], result.books[-1]))
    part = baselines.band(chosen.source, result.strategy, name, draws=draws, workers=workers, first=first, last=last, **setting)
    return part.assign(strategy=result.strategy, band=name)[
        ["strategy", "band", "draw", "pairs", "left_out", *baselines.HEDGES, *[f"{hedge}_turnover" for hedge in baselines.HEDGES]]
    ]


def _limit(part: pd.DataFrame) -> float:
    """A band's 98.3rd percentile; no band, no limit, so no verdict."""
    return baselines.band_limit(baselines.statistic(part)) if len(part) else float("nan")


def judge(chosen, result, bands: pd.DataFrame, table: pd.DataFrame) -> dict:
    """One headline book judged as the protocol says: a row of the verdict
    table. `bands` holds the draws of both its bands and `table` the factors."""
    off = any(result.setting[key] != value for key, value in runner.headline(result.strategy).items())
    if off or result.setting.get("rule", strategies.HEADLINE_RULE) != strategies.HEADLINE_RULE:
        raise ValueError(f"the protocol's verdict is for the headline setting of {result.strategy}, not {result.setting}")
    daily = {hedge: result.daily[hedge] for hedge in baselines.HEDGES}
    found = sharpes(daily)
    parts = {name: bands[bands["band"] == name] for name in baselines.BANDS}
    limits = {name: _limit(part) for name, part in parts.items()}
    lower = lower_variant(found)
    days = daily[lower].index
    added = overlay(daily[lower]["excess"], result.spy)
    spy_sharpe = backtest.measures(result.spy.reindex(days))["sharpe"]
    checked = {hedge: factor_check(daily[hedge]["excess"], table) for hedge in daily}
    return {
        "strategy": result.strategy,
        **{f"sharpe_{hedge}": value for hedge, value in found.items()},
        **{f"{name}_limit": limit for name, limit in limits.items()},
        **{f"{name}_books": len(part) for name, part in parts.items()},
        "random_pairs_run": float(parts["random"]["pairs"].mean()),
        "sector_pairs_run": float(parts["sector"]["pairs"].mean()),
        "sector_left_out_run": float(parts["sector"]["left_out"].mean()),
        **{f"{name}_without_sharpe": int(np.isnan(baselines.statistic(part)).sum()) for name, part in parts.items()},
        "random_turnover": float(parts["random"]["spy_turnover"].median()),
        "sector_turnover": float(parts["sector"]["spy_turnover"].median()),
        "traded_from": f"{days[0]:%Y-%m-%d}",
        "traded_to": f"{days[-1]:%Y-%m-%d}",
        "lower_hedge": lower,
        **verdict(found, limits, spy_sharpe, added),
        "spy_sharpe": spy_sharpe,
        "universe_sharpe": backtest.measures(chosen.equal_weight.reindex(days))["sharpe"],
        **{f"alpha_{hedge}": found_alpha["alpha_year"] for hedge, found_alpha in checked.items()},
        **{f"alpha_t_{hedge}": found_alpha["alpha_t"] for hedge, found_alpha in checked.items()},
        "spy_wealth": added["spy_wealth"],
        "with_book_sharpe": added["sharpe"],
        "with_book_wealth": added["wealth"],
        "first_half": added["first_half"],
        "second_half": added["second_half"],
    }


def assess(
    chosen, results: dict[str, runner.Result], draws: int, workers: int | None = None, done=None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every headline book of `results` judged as the protocol says: the
    verdict table, a row a strategy, and the draws of both their bands.
    `done`, if given, is told of each band as it is run, with the strategy,
    the band, its draws and how many books a draw has."""
    table = factors(chosen.source)
    verdicts, every = [], []
    for name, result in results.items():
        parts = []
        for band in baselines.BANDS:
            parts.append(one_band(chosen, result, band, draws, workers))
            if done is not None:
                done(name, band, parts[-1], len(result.books))
        both = pd.concat(parts, ignore_index=True)
        verdicts.append(judge(chosen, result, both, table))
        every.append(both)
    return pd.DataFrame(verdicts), pd.concat(every, ignore_index=True)
