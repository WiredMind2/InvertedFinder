"""Backtest the monthly strategies built from the scans, along
docs/backtest-protocol.md.

`python run_backtest.py --download` freezes the price history once; after
that every run reads that file. `--baselines 2000` adds the protocol's
verdict on each strategy's headline book; `--grid` the whole grid.
"""

import argparse
import os
import sys
import time

import pandas as pd

from inverted_finder import assessment, backtest_report, baselines, config, formation, history, runner, strategies


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backtest monthly strategies built from the strongest correlations "
        "(docs/backtest-protocol.md)."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--download", action="store_true", help="download and freeze the price history, then stop"
    )
    source.add_argument(
        "--history", metavar="FILE", help="a frozen history (its .json manifest or its .csv.gz file); "
        "default: the newest in data/"
    )
    run = parser.add_argument_group("the run")
    run.add_argument(
        "--strategy",
        choices=[*strategies.STRATEGIES, "all"],
        default="all",
        help="delayed, inverse, pairs, or all of them (default)",
    )
    run.add_argument("--top", type=int, default=25, metavar="N", help="pairs a book at most (default 25)")
    run.add_argument(
        "--threshold",
        type=float,
        default=None,
        metavar="SIGMA",
        help="sigma a signal must pass: the threshold of the delayed and inverse strategies (default 1), "
        "the entry of the pairs rule (default 2)",
    )
    run.add_argument(
        "--execution", choices=["close", "open"], default="open", help="default: open, the protocol's headline"
    )
    run.add_argument(
        "--cost-bps", type=float, default=10.0, metavar="BPS", help="cost a unit of change (default 10)"
    )
    run.add_argument(
        "--rule",
        choices=[*strategies.RULES, "all"],
        default="all",
        help="the inverse strategy's direction rule: all three, the headline first (default)",
    )
    run.add_argument("--start", metavar="YYYY-MM", help="first book's formation month (default 2009-12)")
    run.add_argument("--end", metavar="YYYY-MM", help="last book's formation month (default 2026-10)")
    run.add_argument(
        "--out", metavar="STEM", help="stem of the CSV files under data/ (default data/backtest_<strategy>)"
    )
    judged = parser.add_argument_group("the protocol's verdict and grid")
    judged.add_argument(
        "--grid", action="store_true", help="run every setting of the protocol's grid as well and write it to a CSV file"
    )
    judged.add_argument(
        "--baselines",
        type=int,
        default=None,
        metavar="DRAWS",
        help="judge each strategy's headline book as the protocol says, on DRAWS random books and DRAWS sector-matched "
        "books (2,000 in the protocol); runs the grid as well",
    )
    judged.add_argument(
        "--workers",
        type=int,
        default=None,
        metavar="PROCESSES",
        help="processes to run the baselines on (default: every processor but two)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for message in _problems(args):
        return _usage(message)
    first, last = args.start or formation.FIRST_BOOK, args.end or formation.LAST_BOOK
    try:
        if args.download:
            path, missing = history.freeze_history()
            _warn_missing(missing)
            print(_describe(history.load_history(path)))
            return 0
        path = history.manifest_of(args.history) if args.history else history.latest_history()
        if path is None:
            print("No frozen history in data/: downloading one now (--download takes a fresh one later).")
            path, missing = history.freeze_history()
            _warn_missing(missing)
        loaded = history.load_history(path)
    except history.HistoryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(_describe(loaded))
    wanted = list(strategies.STRATEGIES) if args.strategy == "all" else [args.strategy]
    chosen = runner.library(loaded, first, last)
    if not chosen.books:
        print(f"No book to form between {first} and {last}: the history is too short.")
        return 0
    setting = {"n": args.top, "threshold": args.threshold, "execution": args.execution, "cost_bps": args.cost_bps}
    runs = []  # (strategy, its results: the inverse strategy's three rules, or one)
    for name in wanted:
        if name == "inverse" and args.rule == "all":
            runs.append((name, list(runner.rules(chosen, **setting).values())))
        else:
            rule = strategies.HEADLINE_RULE if args.rule == "all" else args.rule
            runs.append((name, [runner.run(chosen, name, rule=rule, **setting)]))
    for _, results in runs:
        for result in results:
            print()
            print(backtest_report.format_result(result, chosen))
    written = []
    for name, results in runs:
        stem = args.out or config.DATA_DIR / f"backtest_{name}"
        written += backtest_report.write(results, stem)
    whole = args.out or config.DATA_DIR / "backtest"
    if args.grid or args.baselines is not None:
        print(f"\nThe grid: {len(runner.settings(wanted[0]))} settings a strategy, {len(wanted)} strategies, run now.", flush=True)
        table = runner.grid(chosen, wanted)
        written += backtest_report.write_frames({"grid": table}, whole)
    if args.baselines is not None:
        workers = args.workers if args.workers is not None else max(1, (os.cpu_count() or 2) - 2)
        print(
            f"\nBoth bands of each strategy, {args.baselines:,} books a band, on {workers} process"
            f"{'' if workers == 1 else 'es'}: every book is formed and run as a headline book is.",
            flush=True,
        )
        started = time.monotonic()
        verdicts, bands = assessment.assess(
            chosen, {name: results[0] for name, results in runs}, args.baselines, workers,
            done=lambda *notice: _band_done(time.monotonic() - started, *notice),
        )
        print(backtest_report.format_verdict(verdicts))
        written += backtest_report.write_frames({"baselines": bands, "verdict": verdicts}, whole)
    print()
    print(f"Written under {written[0].parent}: " + ", ".join(path.name for path in written))
    return 0


def _band_done(elapsed: float, strategy: str, band: str, draws: pd.DataFrame, books: int) -> None:
    """A line as each band is run: the minutes so far, its books, its limit,
    what its books held."""
    left_out = f", {draws['left_out'].mean() / books:.1f} of them a book left without a match" if band == "sector" else ""
    print(
        f"  [{elapsed / 60:.0f} min] {backtest_report.TITLE[strategy]}, {band} band: {len(draws):,} book"
        f"{'' if len(draws) == 1 else 's'} holding {draws['pairs'].mean() / books:.1f} pairs a book on average"
        f"{left_out}; 98.3rd percentile of the lower Sharpe {baselines.band_limit(baselines.statistic(draws)):+.2f}",
        flush=True,
    )


def _problems(args) -> list[str]:
    """Why the settings cannot run, checked before anything is loaded or downloaded."""
    problems = []
    if args.top < 1:
        problems.append("--top must be at least 1")
    if args.threshold is not None and args.threshold < 0:
        problems.append("--threshold cannot be negative")
    if args.cost_bps < 0:
        problems.append("--cost-bps cannot be negative")
    if args.out and args.strategy == "all":
        problems.append("--out needs one --strategy: the files are named after it")
    if args.rule != "all" and args.strategy != "inverse":
        problems.append("--rule is for --strategy inverse")
    if args.workers is not None and args.workers < 1:
        problems.append("--workers must be at least 1")
    if args.baselines is not None:
        if args.baselines < 1:
            problems.append("--baselines must be at least 1")
        if args.rule != "all":
            problems.append("--baselines judges the inverse strategy's headline rule: it cannot run with --rule")
        wanted = list(strategies.STRATEGIES) if args.strategy == "all" else [args.strategy]
        own = {strategies.ENTRY[name] for name in wanted}
        at_headline = (args.top, args.execution, args.cost_bps) == (
            runner.HEADLINE["n"], runner.HEADLINE["execution"], runner.HEADLINE["cost_bps"]
        )
        if not at_headline or (args.threshold is not None and own != {args.threshold}):
            problems.append(
                "--baselines judges the protocol's headline, 25 pairs, the open execution, 10 bps and each strategy's "
                "own threshold: it cannot run with --top, --threshold, --execution or --cost-bps"
            )
        if args.start is not None or args.end is not None:
            problems.append("--baselines judges the protocol's verdict over its whole period: it cannot run with --start or --end")
    months = {}
    for name, value in (("--start", args.start), ("--end", args.end)):
        if value is not None:
            try:
                months[name] = pd.Period(value, freq="M")
            except ValueError:
                problems.append(f"{name} must be a month, YYYY-MM, not {value!r}")
    if "--start" in months and "--end" in months and months["--start"] > months["--end"]:
        problems.append("--start is after --end")
    return problems


def _usage(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def _describe(loaded: history.History) -> str:
    days = loaded.close.index
    return (
        f"Frozen on {loaded.frozen_on}: {len(days)} trading days from {days[0]:%Y-%m-%d} to {days[-1]:%Y-%m-%d}, "
        f"{loaded.close.shape[1]} tickers, {len(loaded.members)} members "
        f"({int(loaded.members['joined'].notna().sum())} with a joining date) in {loaded.path.name}."
    )


def _warn_missing(missing: list[str]) -> None:
    if missing:
        shown = ", ".join(missing[:8]) + (", ..." if len(missing) > 8 else "")
        print(f"warning: Yahoo returned no prices for {len(missing)} ticker(s): {shown}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
