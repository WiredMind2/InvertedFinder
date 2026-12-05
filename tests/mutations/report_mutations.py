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
    "the inverse summary shown for the delayed strategy": (
        'summary = {"delayed": _delayed_summary, "inverse": _inverse_summary, "pairs": _pairs_summary}[result.strategy]',
        'summary = {"delayed": _inverse_summary, "inverse": _inverse_summary, "pairs": _pairs_summary}[result.strategy]',
    ),
    "the delayed summary shown for the inverse strategy": (
        'summary = {"delayed": _delayed_summary, "inverse": _inverse_summary, "pairs": _pairs_summary}[result.strategy]',
        'summary = {"delayed": _delayed_summary, "inverse": _delayed_summary, "pairs": _pairs_summary}[result.strategy]',
    ),
    "the headline's note under every rule": (
        "lines.append(HEADLINE_NOTE if rule == strategies.HEADLINE_RULE else REPORTED_NOTE)",
        "lines.append(HEADLINE_NOTE)",
    ),
    "the reported rules' note under the headline": (
        "lines.append(HEADLINE_NOTE if rule == strategies.HEADLINE_RULE else REPORTED_NOTE)",
        "lines.append(REPORTED_NOTE)",
    ),
    "the rule left out of the pair's figures under the headline": (
        'if result.setting.get("rule") == strategies.HEADLINE_RULE:',
        "if False:",
    ),
    "the yearly medians of strength, not of correlation": (
        """lines.append("  " + "  ".join(f"{by_year['correlation'].median()[year]:>+7.3f}" for year in chunk))""",
        """lines.append("  " + "  ".join(f"{by_year['strength'].median()[year]:>+7.3f}" for year in chunk))""",
    ),
    "the yearly medians left out of the inverse report": (
        """lines.append("  " + "  ".join(f"{by_year['correlation'].median()[year]:>+7.3f}" for year in chunk))""",
        "pass",
    ),
    "the share of pairs with a positive formation correlation, not negative": (
        """lines.append("  " + "  ".join(f"{(by_year.get_group(year)['correlation'] < 0).mean():>7.0%}" for year in chunk))""",
        """lines.append("  " + "  ".join(f"{(by_year.get_group(year)['correlation'] > 0).mean():>7.0%}" for year in chunk))""",
    ),
    "the whole run's share negative counted from the positive pairs": (
        'negative = (pairs["correlation"] < 0).mean()',
        'negative = (pairs["correlation"] > 0).mean()',
    ),
    "the whole run's share negative left out of the inverse report": (
        'negative = (pairs["correlation"] < 0).mean()',
        'negative = float("nan")',
    ),
    "the files without the rule a row belongs to": (
        '"rule": setting.get("rule", ""),',
        '"rule": "",',
    ),
    "the pairs file without the rule a row belongs to": (
        'listed.append(result.pairs.assign(strategy=result.strategy, rule=result.setting.get("rule", "")))',
        "listed.append(result.pairs.assign(strategy=result.strategy))",
    ),
    "the files without the strategy a row belongs to": (
        'listed.append(result.pairs.assign(strategy=result.strategy, rule=result.setting.get("rule", "")))',
        'listed.append(result.pairs.assign(rule=result.setting.get("rule", "")))',
    ),
}

ONLY = (  # the tests of the report and its files
    "test_the_report_shows_every_figure_by_period_and_hedge",
    "test_every_period_of_a_long_run_gets_its_own_figures",
    "test_a_run_is_written_to_three_files",
    "test_the_inverse_report_marks_its_headline_rule_and_prints_the_medians_by_year",
    "test_the_inverse_report_says_how_many_of_its_pairs_were_indeed_inverse",
    "test_the_inverse_rules_stack_in_the_same_files",
)

if __name__ == "__main__":
    sys.exit(1 if _runner.check(test_strategies, "backtest_report", BREAKS, PATH, "inverted_finder", only=ONLY) else 0)
