"""Backtest the monthly strategies built from the scans, along
docs/backtest-protocol.md.

`python run_backtest.py --download` freezes the price history once; after
that every run reads that file.
"""

import argparse
import sys

from inverted_finder import history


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
        print(_describe(history.load_history(path)))
    except history.HistoryError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("Nothing to run yet: the strategies are built one story at a time.")
    return 0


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
