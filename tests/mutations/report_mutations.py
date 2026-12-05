"""Break one rule of `inverted_finder/backtest_report.py` at a time, by
rewriting a line of its source, and check that a test notices each break.

    python tests/mutations/report_mutations.py

Exit status 0 when every break is noticed.
"""
import sys

import _runner
import test_strategies

PATH = _runner.ROOT / "inverted_finder" / "backtest_report.py"

BREAKS = {
    "SPY measured over the whole history, not the run's sessions": (
        "rows.append(_row(label, backtest.measures(frame.reindex(cut.index)), False))",
        "rows.append(_row(label, backtest.measures(backtest.by_period(frame)[period]), False))",
    ),
    "cash measured over the whole history, not the run's sessions": (
        'cash = chosen.spy["cash"].reindex(cut.index).to_numpy()',
        'cash = backtest.by_period(chosen.spy)[period]["cash"].to_numpy()',
    ),
    "the book's own figures swapped for the whole period's": (
        "rows = [_row(label, measures.loc[hedge, period], True) for hedge, label in ROWS if hedge in result.daily]",
        "rows = [_row(label, measures.loc[hedge, 'whole'], True) for hedge, label in ROWS if hedge in result.daily]",
    ),
    "the book's rows without its turnover and parts": (
        "rows = [_row(label, measures.loc[hedge, period], True) for hedge, label in ROWS if hedge in result.daily]",
        "rows = [_row(label, measures.loc[hedge, period], False) for hedge, label in ROWS if hedge in result.daily]",
    ),
}

if __name__ == "__main__":
    sys.exit(1 if _runner.check(test_strategies, "backtest_report", BREAKS, PATH, "inverted_finder") else 0)
