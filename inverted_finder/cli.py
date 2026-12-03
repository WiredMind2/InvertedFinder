"""Command line: load a universe, fetch daily closes, rank inverse pairs, report."""

import argparse
import sys
import warnings
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import analytics, config, provider, report, universe
from .provider import PriceDownloadError

CALENDAR_DAYS_PER_RETURN = 1.6  # trading days to calendar days, holidays included
DEFAULT_OUT = config.DATA_DIR / "inverse_pairs.csv"
MARKET_TZ = "America/New_York"
MARKET_CLOSE_HOUR = 16


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--universe",
        default="sp500",
        help="'sp500', or the path of a ticker file (one per line, or the first CSV column)",
    )
    source.add_argument(
        "--tickers",
        help="comma-separated tickers; skips the S&P 500 list",
    )
    parser.add_argument(
        "--refresh-universe",
        action="store_true",
        help="fetch the S&P 500 list again even if it is cached",
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=analytics.DEFAULT_LOOKBACK,
        help="daily returns in the ranking window",
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=analytics.DEFAULT_RECENT,
        help="closes spanned by the recent-return columns",
    )
    parser.add_argument(
        "--top", type=int, default=25, help="pairs to print and write"
    )
    parser.add_argument(
        "--min-periods",
        type=int,
        default=analytics.DEFAULT_MIN_PERIODS,
        help="returns a ticker needs in the window to be ranked",
    )
    parser.add_argument(
        "--min-abs-corr",
        type=float,
        default=0.0,
        help="keep only pairs with corr <= -VALUE",
    )
    parser.add_argument(
        "--stable-only",
        action="store_true",
        help="keep only pairs also negatively correlated in the window before",
    )
    parser.add_argument(
        "--out",
        default=argparse.SUPPRESS,
        help="CSV output path (default: data/inverse_pairs.csv in the project folder)",
    )
    return parser


def fetch_window(lookback: int, today: date | None = None) -> tuple[str, str]:
    """Start and end dates that cover two windows of `lookback` daily returns."""
    today = today or date.today()
    days = int(lookback * 2 * CALENDAR_DAYS_PER_RETURN) + 10
    return str(today - timedelta(days=days)), str(today + timedelta(days=1))


def intraday_note(closes: pd.DataFrame, now=None) -> str:
    """A note when the last bar is today's and the US session has not closed."""
    now = now or pd.Timestamp.now(tz=MARKET_TZ)
    if closes.index[-1].date() == now.date() and now.hour < MARKET_CLOSE_HOUR:
        return "; last bar is today's, still forming"
    return ""


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = _print_warning
        return _run(args)


def _run(args: argparse.Namespace) -> int:
    out = Path(getattr(args, "out", None) or DEFAULT_OUT)
    try:
        tickers = _universe(args)
        closes, missing = provider.fetch_closes(tickers, *fetch_window(args.lookback))
        ranking = analytics.rank_inverse_pairs(
            closes,
            lookback=args.lookback,
            recent=args.recent,
            min_periods=args.min_periods,
        )
        selected = analytics.select_pairs(
            ranking.pairs, args.min_abs_corr, args.stable_only, top=args.top
        )
        qualifying = len(
            analytics.select_pairs(ranking.pairs, args.min_abs_corr, args.stable_only)
        )

        missing_note = (
            f" ({len(missing)} without data: {', '.join(missing)})" if missing else ""
        )
        print(
            f"Universe: {len(tickers) - len(missing)} of {len(tickers)} tickers have "
            f"prices{missing_note}"
        )
        print(
            f"Prices: {closes.index[0]:%Y-%m-%d} to {closes.index[-1]:%Y-%m-%d}, "
            f"{len(closes)} trading days (Yahoo daily adjusted closes)"
            f"{intraday_note(closes)}"
        )
        print(report.format_table(selected, args.recent))
        report.write_csv(selected, out)
        for line in report.summary_lines(ranking, selected, qualifying, out):
            print(line)
    except (PriceDownloadError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _universe(args: argparse.Namespace) -> list[str]:
    if args.tickers:
        return universe.parse_ticker_list(args.tickers)
    if args.universe.lower() == "sp500":
        return universe.load_sp500(refresh=args.refresh_universe)
    return universe.load_tickers_file(args.universe)


def _print_warning(message, *args) -> None:
    print(f"warning: {message}", file=sys.stderr)
