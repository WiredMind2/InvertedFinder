"""Command line: load a universe, fetch daily closes, rank pairs, report.

Two modes. `inverse` ranks pairs whose daily returns move in opposite
directions. `lagged` ranks delayed pairs: one ticker follows another.
"""

import argparse
import sys
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from . import analytics, config, lagged, provider, report, universe
from .provider import PriceDownloadError

CALENDAR_DAYS_PER_RETURN = 1.6  # trading days to calendar days, holidays included
DEFAULT_OUT = config.DATA_DIR / "inverse_pairs.csv"
DEFAULT_OUT_LAGGED = config.DATA_DIR / "lagged_pairs.csv"
MODES = ("inverse", "lagged")
LAGGED_ONLY_OPTIONS = ("max_lag", "min_edge")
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
        "--mode",
        choices=MODES,
        default="inverse",
        help="'inverse': pairs moving in opposite directions; 'lagged': one ticker follows another",
    )
    parser.add_argument(
        "--max-lag",
        type=int,
        default=argparse.SUPPRESS,  # rejected outside lagged mode, so no default is shown
        help=(
            f"lagged mode: largest delay tried, in trading days (default: {lagged.DEFAULT_MAX_LAG})"
        ),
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
        default=argparse.SUPPRESS,
        help=(
            "minimum magnitude. inverse mode: keep pairs with corr <= -VALUE "
            f"(default {0.0}); lagged mode: keep pairs whose robust strength "
            f"is >= VALUE (default {lagged.DEFAULT_MIN_STRENGTH})"
        ),
    )
    parser.add_argument(
        "--min-edge",
        type=float,
        default=argparse.SUPPRESS,  # rejected outside lagged mode, so no default is shown
        help=(
            "lagged mode: the lagged strength must exceed the same-day and the reverse strength "
            f"by this much (default: {lagged.DEFAULT_MIN_EDGE})"
        ),
    )
    parser.add_argument(
        "--min-prior",
        type=float,
        default=lagged.DEFAULT_MIN_PRIOR,
        help=(
            "keep only pairs whose correlation (inverse mode) or robust strength (lagged mode) "
            "in the window before has the same sign and at least this magnitude"
        ),
    )
    parser.add_argument(
        "--stable-only",
        action="store_true",
        help="keep only pairs whose correlation in the window before has the same sign (inverse mode: negative)",
    )
    parser.add_argument(
        "--out",
        default=argparse.SUPPRESS,
        help=(
            "CSV output path (default: data/inverse_pairs.csv, or "
            "data/lagged_pairs.csv in lagged mode, in the project folder)"
        ),
    )
    return parser


def fetch_window(lookback: int, today: date | None = None) -> tuple[str, str]:
    """Start and end dates that cover two windows of `lookback` daily returns."""
    today = today or date.today()
    days = int(lookback * 2 * CALENDAR_DAYS_PER_RETURN) + 10
    return str(today - timedelta(days=days)), str(today + timedelta(days=1))


def intraday_note(closes: pd.DataFrame, now=None) -> str:
    """A note when the last bar is today's and the US session has not closed."""
    return "; last bar is today's, still forming" if is_forming(closes, now) else ""


def is_forming(closes: pd.DataFrame, now=None) -> bool:
    """Whether the last bar is today's and the US session has not closed."""
    now = now or pd.Timestamp.now(tz=MARKET_TZ)
    return closes.index[-1].date() == now.date() and now.hour < MARKET_CLOSE_HOUR


def missing_days(closes: pd.DataFrame, now=None) -> list[str]:
    """Business days after the last close that should have closed by now and
    have no prices. A market holiday looks the same; the scan cannot tell."""
    now = now or pd.Timestamp.now(tz=MARKET_TZ)
    last = pd.Timestamp(closes.index[-1].date())
    until = pd.Timestamp(now.date())
    if now.hour < MARKET_CLOSE_HOUR:  # today's bar has not closed yet
        until -= pd.Timedelta(days=1)
    if last >= until:
        return []
    return [f"{day:%Y-%m-%d}" for day in pd.bdate_range(last + pd.Timedelta(days=1), until)]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode != "lagged" and any(hasattr(args, name) for name in LAGGED_ONLY_OPTIONS):
        parser.error("--max-lag and --min-edge apply to --mode lagged")
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = _print_warning
        return _run(args)


def _run(args: argparse.Namespace) -> int:
    lagged_mode = args.mode == "lagged"
    out = Path(getattr(args, "out", None) or (DEFAULT_OUT_LAGGED if lagged_mode else DEFAULT_OUT))
    min_abs_corr = getattr(args, "min_abs_corr", None)
    if min_abs_corr is None:
        min_abs_corr = lagged.DEFAULT_MIN_STRENGTH if lagged_mode else 0.0
    max_lag = getattr(args, "max_lag", lagged.DEFAULT_MAX_LAG)
    min_edge = getattr(args, "min_edge", lagged.DEFAULT_MIN_EDGE)
    try:
        if args.top < 1:
            raise ValueError("top must be at least 1")
        # Reject settings that cannot work before anything is downloaded.
        if lagged_mode:
            lagged.check_settings(max_lag, args.lookback, args.recent, args.min_periods)
            lagged.check_thresholds(min_abs_corr, min_edge, args.min_prior)
        else:
            analytics.check_settings(args.lookback, args.recent, args.min_periods)
            analytics.check_thresholds(min_abs_corr, args.min_prior)
        tickers = _universe(args)
        closes, missing = provider.fetch_closes(tickers, *fetch_window(args.lookback))
        gaps = missing_days(closes)
        if gaps:
            unit = "business day" if len(gaps) == 1 else "business days"
            warnings.warn(
                f"Yahoo returned no prices for {len(gaps)} {unit} ending {gaps[-1]}; "
                f"the scan ends on {closes.index[-1]:%Y-%m-%d}"
            )
        chance = None
        if lagged_mode:
            ranking = lagged.rank_lagged_pairs(
                closes,
                max_lag=max_lag,
                lookback=args.lookback,
                recent=args.recent,
                min_periods=args.min_periods,
            )
            qualifying = lagged.select_pairs(
                ranking.pairs, min_abs_corr, min_edge, args.min_prior, args.stable_only
            )
            selected = _top(qualifying, args.top, lagged.LAG_COLUMNS)
            base = len(lagged.select_pairs(ranking.pairs, min_abs_corr, min_edge))
            chance = lagged.chance_hits(ranking, min_abs_corr, min_edge)
            table = report.format_lagged_table(selected)
            summary = report.lagged_summary_lines(
                ranking, selected, qualifying, base, chance, min_abs_corr, out
            )
            columns = lagged.LAG_COLUMNS
        else:
            ranking = analytics.rank_inverse_pairs(
                closes,
                lookback=args.lookback,
                recent=args.recent,
                min_periods=args.min_periods,
            )
            qualifying = analytics.select_pairs(
                ranking.pairs, min_abs_corr, args.stable_only, min_prior=args.min_prior
            )
            selected = _top(qualifying, args.top, analytics.REPORT_COLUMNS)
            table = report.format_table(selected, args.recent)
            summary = report.summary_lines(ranking, selected, len(qualifying), out)
            columns = analytics.REPORT_COLUMNS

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
        print(table)
        report.write_csv(selected, out, columns)
        report.write_full_results(
            ranking.pairs,
            qualifying,
            closes,
            out,
            columns,
            _scan_meta(
                args, ranking, closes, missing, min_abs_corr, min_edge, max_lag,
                forming=is_forming(closes), gaps=gaps, qualifying=len(qualifying),
                significant=int(qualifying["significant_sidak"].sum()),
                shown=len(selected), chance=chance,
            ),
        )
        for line in summary:
            print(line)
    except (PriceDownloadError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _scan_meta(
    args, ranking, closes, missing, min_abs_corr, min_edge, max_lag,
    forming: bool, gaps: list[str], **counts,
) -> dict:
    """What a scan did, kept with the files it leaves behind."""
    lagged_mode = args.mode == "lagged"
    settings = {
        "universe": args.tickers or args.universe,
        "lookback": args.lookback,
        "recent": args.recent,
        "min_periods": args.min_periods,
        "min_abs_corr": min_abs_corr,
        "min_prior": args.min_prior,
        "stable_only": args.stable_only,
        "top": args.top,
    }
    if lagged_mode:
        settings["max_lag"] = max_lag
        settings["min_edge"] = min_edge
        tested, skipped, median = (
            ranking.correlations_tested, ranking.pairs_untested, ranking.median_strength,
        )
    else:
        tested, skipped, median = ranking.pairs_tested, ranking.pairs_untested, ranking.median_corr
    median = None if pd.isna(median) else float(median)

    def window(start, end, returns):
        return {
            "start": None if start is None else f"{start:%Y-%m-%d}",
            "end": None if end is None else f"{end:%Y-%m-%d}",
            "returns": returns,
        }

    return {
        "mode": args.mode,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prices": {
            "first": f"{closes.index[0]:%Y-%m-%d}",
            "last": f"{closes.index[-1]:%Y-%m-%d}",
            "trading_days": len(closes),
            "with_data": closes.shape[1],
            "missing": list(missing),
            "last_bar_forming": bool(forming),
            "missing_days": list(gaps),
        },
        "settings": settings,
        "windows": {
            "ranking": window(ranking.window_start, ranking.window_end, ranking.window_returns),
            "prior": window(ranking.prior_start, ranking.prior_end, ranking.prior_returns),
        },
        "tested": {
            "count": int(tested),
            "unit": "leader-follower-lag correlations" if lagged_mode else "pairs",
            "skipped": int(skipped),
            "retained_tickers": ranking.retained,
            "excluded_tickers": ranking.excluded,
        },
        "sidak_alpha": float(ranking.sidak_alpha),
        "median": median,
        **counts,
    }


def _top(qualifying: pd.DataFrame, top: int, columns: list[str]) -> pd.DataFrame:
    """The first `top` qualifying pairs, numbered 1..K."""
    selected = qualifying.head(top).copy()
    selected["rank"] = range(1, len(selected) + 1)
    return selected.reset_index(drop=True)[columns]


def _universe(args: argparse.Namespace) -> list[str]:
    if args.tickers:
        return universe.parse_ticker_list(args.tickers)
    if args.universe.lower() == "sp500":
        return universe.load_sp500(refresh=args.refresh_universe)
    return universe.load_tickers_file(args.universe)


def _print_warning(message, *args) -> None:
    print(f"warning: {message}", file=sys.stderr)
