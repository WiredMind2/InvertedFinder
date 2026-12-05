"""The protocol's baselines: random books and sector-matched books, each run
through the engine as a headline book is, down to one Sharpe under each hedge.

A random book takes, every month, pairs in a random order from the table its
strategy's strongest N come from, so that every pair keeps what the formation
found for it. A sector-matched book replaces each selected pair, in rank
order, with a random pair of the same two sectors. The readings are in the
last section of `docs/backtest-protocol.md`.

The books are formed one at a time and every draw is run through a book
before the next is formed: a worker never holds more than one book's matrices.
"""

from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest, formation, history, strategies

SEED = 20261204
BANDS = ("random", "sector")
HEDGES = ("spy", "universe")  # a random book's statistic is the lower Sharpe of these two
GUARD = 0.983  # a headline book's Sharpe has to be above this quantile of both bands


def random_pairs(ranked: pd.DataFrame, n: int, seed) -> pd.DataFrame:
    """Up to `n` pairs taken in a random order from a mode's ranked pairs,
    each stock in at most one of them: the selection's rule with chance in
    place of rank. Each pair keeps what the formation found for it."""
    first, second = ranked["first"].to_numpy(), ranked["second"].to_numpy()
    taken: set[str] = set()
    picked = []
    for k in np.random.default_rng(seed).permutation(len(ranked)):
        if first[k] not in taken and second[k] not in taken:
            taken.update((first[k], second[k]))
            picked.append(int(k))
            if len(picked) == n:
                break
    return _taken(ranked, picked)


def _taken(ranked: pd.DataFrame, picked: list[int]) -> pd.DataFrame:
    """The ranked rows `picked`, in the order taken, ranked 1, 2, ... as `formation.select` lays them out."""
    table = ranked.iloc[picked].reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    return table


def sector_codes(ranked: pd.DataFrame, sectors, numbers: dict | None = None) -> tuple[np.ndarray, dict]:
    """A number for every ranked pair, the same for every pair of the same
    two sectors in either order; and the table that gives the numbers. A
    stock whose sector is not known is a sector of its own."""
    known = sectors.fillna("unknown")
    keys = [tuple(sorted((known[first], known[second]))) for first, second in zip(ranked["first"], ranked["second"])]
    if numbers is None:
        numbers = {key: number for number, key in enumerate(sorted(set(keys)))}
    return np.array([numbers[key] for key in keys], dtype=int), numbers


def matched_pairs(ranked: pd.DataFrame, selected: pd.DataFrame, codes: np.ndarray, wanted: np.ndarray, seed) -> pd.DataFrame:
    """Each selected pair, in rank order, replaced by a random pair from
    `ranked` with the same two sectors (`wanted` giving each selected pair's
    number among `codes`) and with its stocks in no pair already placed. A
    selected pair with none left is left out."""
    first, second = ranked["first"].to_numpy(), ranked["second"].to_numpy()
    draw = np.random.default_rng(seed)
    taken: set[str] = set()
    picked = []
    for code in wanted:
        for k in draw.permutation(np.flatnonzero(codes == code)):
            if first[k] not in taken and second[k] not in taken:
                taken.update((first[k], second[k]))
                picked.append(int(k))
                break
    return _taken(ranked, picked)


def draw_pairs(
    ranked: pd.DataFrame, n: int, draw: int, month: int, band: str, codes=None, wanted=None, selected=None
) -> pd.DataFrame:
    """One month's pairs for draw number `draw` of a band, seeded with that
    number and the month's."""
    seed = [SEED, draw, month]
    if band == "random":
        return random_pairs(ranked, n, seed)
    return matched_pairs(ranked, selected, codes, wanted, seed)


def run_draws(
    source: history.History,
    strategy: str,
    band: str,
    draws,
    n: int = 25,
    execution: str = "open",
    cost_bps: float = backtest.COST_BPS,
    hedges=HEDGES,
    first=formation.FIRST_BOOK,
    last=formation.LAST_BOOK,
) -> pd.DataFrame:
    """Every number in `draws` run as a headline book is, in this process:
    one row a draw, with its Sharpe and its turnover a year under each hedge,
    how many pairs it held over the period and how many of its selected
    pairs had no match."""
    if band not in BANDS:
        raise ValueError(f"unknown band: {band}")
    threshold = strategies.ENTRY[strategy]
    state = {
        draw: {
            "held": {hedge: backtest.nothing_held() for hedge in hedges},
            "frames": {hedge: [] for hedge in hedges},
            "before": None,
        }
        for draw in draws
    }
    pairs_held, left_out = {draw: 0 for draw in draws}, {draw: 0 for draw in draws}
    sectors = source.members["sector"]
    for month, book in enumerate(formation.books(source, first, last)):
        sessions = backtest.month_of(source, book)
        ranked = formation.ranked(book, strategy)
        codes, wanted, selected = None, None, None
        if band == "sector":
            selected = formation.select(book, strategy, n)
            codes, numbers = sector_codes(ranked, sectors)
            wanted = sector_codes(selected, sectors, numbers)[0]
        for draw in draws:
            pairs = draw_pairs(ranked, n, draw, month, band, codes, wanted, selected)
            current = state[draw]
            if strategy == "pairs":
                held = strategies.pairs_rule(book, sessions, pairs, threshold, current["before"])
                plan = strategies.pairs_plan(book, sessions, held, current["before"], execution)
                current["before"] = held
            else:
                signal = (
                    strategies.inverse(book, sessions, pairs, threshold) if strategy == "inverse"
                    else strategies.delayed(book, sessions, pairs, threshold)
                )
                plan = backtest.one_day(signal.rows, execution)
            for hedge in hedges:
                figure = backtest.run_book(book, sessions, plan, hedge, n, cost_bps, current["held"][hedge])
                current["frames"][hedge].append(backtest.book_frame(figure, sessions))
            pairs_held[draw] += len(pairs)
            left_out[draw] += 0 if selected is None else len(selected) - len(pairs)
    rows = []
    for draw in draws:
        row = {"draw": draw, "pairs": pairs_held[draw], "left_out": left_out[draw]}
        for hedge in hedges:
            current = state[draw]
            daily = backtest.finish(current["frames"][hedge], current["held"][hedge], n, cost_bps)
            figures = backtest.measures(daily)
            row[hedge], row[f"{hedge}_turnover"] = figures["sharpe"], figures["turnover_year"]
        rows.append(row)
    return pd.DataFrame(rows)


def statistic(draws: pd.DataFrame, hedges=HEDGES) -> np.ndarray:
    """What a random book is judged on: the lower Sharpe of its two hedges."""
    return draws[list(hedges)].to_numpy(dtype=float).min(axis=1)


def band_limit(sharpes: np.ndarray, guard: float = GUARD) -> float:
    """The `guard` quantile of a band, between its two draws."""
    return float(np.nanquantile(np.asarray(sharpes, dtype=float), guard))


_WORKER: dict = {}  # what a worker process holds: the frozen history and the period


def _start(manifest, first, last) -> None:
    _WORKER.update(source=history.load_history(manifest), first=first, last=last)


def _task(task) -> pd.DataFrame:
    strategy, band, draws, setting = task
    return run_draws(_WORKER["source"], strategy, band, draws, first=_WORKER["first"], last=_WORKER["last"], **setting)


def band(
    source: history.History,
    strategy: str,
    name: str,
    draws: int = 2000,
    workers: int | None = None,
    chunk: int | None = None,
    first=formation.FIRST_BOOK,
    last=formation.LAST_BOOK,
    **setting,
) -> pd.DataFrame:
    """Every draw of a band: `run_draws` over the draws 0 to `draws` - 1, in
    chunks split over `workers` processes (in this one when there is a single
    worker). A worker process reloads the history from its file, so more than
    one worker needs a history that was loaded from one. A chunk is `chunk`
    draws; unless given, two rounds of chunks a worker when there are
    several, and the whole band in one when there is one, because the books
    are formed again for every chunk."""
    if chunk is None:
        chunk = draws if workers is None or workers <= 1 else max(1, -(-draws // (2 * workers)))
    numbers = list(range(draws))
    tasks = [
        (strategy, name, numbers[start : start + chunk], setting) for start in range(0, draws, chunk)
    ]
    if workers is None or workers <= 1:
        parts = [run_draws(source, *task[:3], first=first, last=last, **task[3]) for task in tasks]
    else:
        with get_context("spawn").Pool(workers, _start, (history.manifest_of(source.path), first, last)) as pool:
            parts = pool.map(_task, tasks)
    return pd.concat(parts, ignore_index=True).sort_values("draw").reset_index(drop=True)
