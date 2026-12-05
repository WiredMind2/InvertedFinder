"""Backtest the monthly strategies built from the scans, along
docs/backtest-protocol.md.

`python run_backtest.py --download` freezes the price history once; after
that every run reads that file.
"""

import argparse
import sys

import pandas as pd

from inverted_finder import backtest_report, config, formation, history, runner, strategies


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
        default=1.0,
        metavar="SIGMA",
        help="signal threshold for the delayed and inverse strategies (default 1)",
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
    for name in wanted:
        if name == "pairs":
            print("The pairs rule is not built yet (--strategy pairs).")
    wanted = [name for name in wanted if name != "pairs"]
    chosen = runner.library(loaded, first, last)
    if not chosen.books:
        print(f"No book to form between {first} and {last}: the history is too short.")
        return 0
    setting = {"n": args.top, "threshold": args.threshold, "execution": args.execution, "cost_bps": args.cost_bps}
    runs = []  # (strategy, its results: the inverse strategy's three rules, or one)
    for name in wanted:
        if name == "delayed":
            runs.append((name, [runner.run(chosen, "delayed", **setting)]))
        elif args.rule == "all":
            runs.append((name, list(runner.rules(chosen, **setting).values())))
        else:
            runs.append((name, [runner.run(chosen, "inverse", rule=args.rule, **setting)]))
    for _, results in runs:
        for result in results:
            print()
            print(backtest_report.format_result(result, chosen))
    written = []
    for name, results in runs:
        stem = args.out or config.DATA_DIR / f"backtest_{name}"
        written += backtest_report.write(results, stem)
    print()
    print(f"Written under {written[0].parent}: " + ", ".join(path.name for path in written))
    return 0


def _problems(args) -> list[str]:
    """Why the settings cannot run, checked before anything is loaded or downloaded."""
    problems = []
    if args.top < 1:
        problems.append("--top must be at least 1")
    if args.threshold < 0:
        problems.append("--threshold cannot be negative")
    if args.cost_bps < 0:
        problems.append("--cost-bps cannot be negative")
    if args.out and args.strategy == "all":
        problems.append("--out needs one --strategy: the files are named after it")
    if args.rule != "all" and args.strategy != "inverse":
        problems.append("--rule is for --strategy inverse")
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
