"""Break one line at a time of the assessment, the baselines, the grid or the
verdict table, and check that a test in `tests/test_assessment.py` or
`tests/test_baselines.py` notices each break.

    python tests/mutations/assessment_mutations.py

Exit status 0 when every break is noticed.
"""
import sys

import _runner
import test_assessment
import test_baselines
import test_strategies

ASSESSMENT = _runner.ROOT / "inverted_finder" / "assessment.py"
BASELINES = _runner.ROOT / "inverted_finder" / "baselines.py"
RUNNER = _runner.ROOT / "inverted_finder" / "runner.py"
REPORT = _runner.ROOT / "inverted_finder" / "backtest_report.py"

FRAME = {
    "the universe's return shown above cash as its whole return": (
        'equal_weight["excess"] = equal_weight["total"] - cash',
        'equal_weight["excess"] = equal_weight["total"]',
    ),
}

FACTORS = {
    "a stock whose sector is not known sorted with the others": (
        "for name in sorted(set(sector.dropna())):",
        "for name in sorted(set(sector)):",
    ),
    "a stock counted from the session it joined": (
        "close.index.to_numpy()[:-1][:, None] > joined[None, :]",
        "close.index.to_numpy()[:-1][:, None] >= joined[None, :]",
    ),
    "a stock without a return counted in a sector's mean": (
        ".sum(axis=1) / count - cash, np.nan)",
        ".sum(axis=1) / mine.sum() - cash, np.nan)",
    ),
    "a sector's return not above cash": (
        ".sum(axis=1) / count - cash, np.nan)",
        ".sum(axis=1) / count, np.nan)",
    ),
    "the return left after the factors left a day": (
        '"alpha_year": alpha * backtest.TRADING_DAYS,',
        '"alpha_year": alpha,',
    ),
    "the factor check's t-statistic as if the days were independent": (
        "lag = min(backtest.automatic_lag(count), count - 1)",
        "lag = 0",
    ),
}

OVERLAY = {
    "the book's excess return kept out of SPY's wealth": (
        '"wealth": float(np.prod(1.0 + total + book)),',
        '"wealth": float(np.prod(1.0 + total)),',
    ),
    "the book's excess return kept out of SPY's Sharpe": (
        '"sharpe": sharpe(market + book),',
        '"sharpe": sharpe(market),',
    ),
    "the halves of the period cut elsewhere": (
        "half = len(book) // 2",
        "half = len(book) * 3 // 4",
    ),
}

VERDICT = {
    "judged on the higher Sharpe": (
        "np.min([sharpes[hedge] for hedge in baselines.HEDGES])",
        "np.max([sharpes[hedge] for hedge in baselines.HEDGES])",
    ),
    "a Sharpe at a band counted above it": (
        "all(lower > limits[name] for name in baselines.BANDS)",
        "all(lower >= limits[name] for name in baselines.BANDS)",
    ),
    "above one band enough": (
        "all(lower > limits[name] for name in baselines.BANDS)",
        "any(lower > limits[name] for name in baselines.BANDS)",
    ),
    "SPY's Sharpe no bar": (
        "elif lower > spy_sharpe:",
        "elif True:",
    ),
    "a lower wealth accepted": (
        'added["sharpe"] > added["spy_sharpe"] and added["wealth"] > added["spy_wealth"]',
        'added["sharpe"] > added["spy_sharpe"]',
    ),
    "a losing first half accepted": (
        'and added["first_half"] > 0.0 and added["second_half"] > 0.0',
        'and added["second_half"] > 0.0',
    ),
    "a losing second half accepted": (
        'and added["first_half"] > 0.0 and added["second_half"] > 0.0',
        'and added["first_half"] > 0.0',
    ),
}

JUDGE = {
    "the band at another cost": (
        'setting = {key: result.setting[key] for key in ("n", "execution", "cost_bps")}',
        'setting = {key: result.setting[key] for key in ("n", "execution", "cost_bps")} | {"cost_bps": 0.0}',
    ),
    "the band over another period": (
        'first, last = (f"{book.formed_on:%Y-%m}" for book in (result.books[0], result.books[-1]))',
        'first, last = (f"{book.formed_on:%Y-%m}" for book in (result.books[0], result.books[-2]))',
    ),
    "the lower variant taken from the higher Sharpe": (
        'return "universe" if found["universe"] < found["spy"] else "spy"',
        'return "spy" if found["universe"] < found["spy"] else "universe"',
    ),
    "a book at another setting judged": (
        "off = any(result.setting[key] != value for key, value in runner.headline(result.strategy).items())",
        "off = False",
    ),
    "a book under another direction rule judged": (
        'if off or result.setting.get("rule", strategies.HEADLINE_RULE) != strategies.HEADLINE_RULE:',
        "if off:",
    ),
    "SPY's Sharpe over the history, not the run": (
        'spy_sharpe = backtest.measures(result.spy.reindex(days))["sharpe"]',
        'spy_sharpe = backtest.measures(result.spy)["sharpe"]',
    ),
    "a book without a Sharpe counted in its band": (
        "int(np.isnan(baselines.statistic(part)).sum())",
        "int(0)",
    ),
    "a band's turnover averaged, not taken at its median": (
        '"random_turnover": float(parts["random"]["spy_turnover"].median()),',
        '"random_turnover": float(parts["random"]["spy_turnover"].mean()),',
    ),
}

GRID = {
    "the headline not first": (
        "return sorted(grid, key=lambda setting: setting != headline(strategy))",
        "return grid",
    ),
    "the headline at another threshold": (
        'return {**HEADLINE, "threshold": strategies.ENTRY[strategy]}',
        'return {**HEADLINE, "threshold": 1.0}',
    ),
    "the headline at no cost": (
        'HEADLINE = {"n": 25, "execution": "open", "cost_bps": backtest.COST_BPS}',
        'HEADLINE = {"n": 25, "execution": "open", "cost_bps": 0.0}',
    ),
    "the grid without its cheapest settings": (
        "for cost_bps in (0.0, backtest.COST_BPS)",
        "for cost_bps in (backtest.COST_BPS,)",
    ),
    "the grid without its largest books": (
        "for n in GRID_N",
        "for n in GRID_N[:2]",
    ),
    "every setting marked the headline": (
        '"headline": setting == first,',
        '"headline": True,',
    ),
}

VERDICT_TABLE = {
    "the guard shown held": (
        '"yes" if row.guard else "no",',
        '"yes",',
    ),
    "SPY's column given the book's Sharpe": (
        '            _cell(row.spy_sharpe, "num"),\n            "yes" if row.guard else "no",',
        '            _cell(row.lower, "num"),\n            "yes" if row.guard else "no",',
    ),
    "the two bands swapped": (
        '            _cell(row.random_limit, "num"),\n            _cell(row.sector_limit, "num"),',
        '            _cell(row.sector_limit, "num"),\n            _cell(row.random_limit, "num"),',
    ),
    "the number of books in a band": (
        'books = " and ".join(f"{count:,} book',
        'books = " and ".join(f"{2000:,} book',
    ),
    "one book a band shown in the plural": (
        "book{'' if count == 1 else 's'}",
        "book{'s'}",
    ),
    "the lower variant named as SPY's": (
        "HEDGE_NAME[row.lower_hedge]",
        '"SPY"',
    ),
    "the halves swapped": (
        "f\"excess return: {_cell(row.first_half, 'pct')} over the first half of the run, \"",
        "f\"excess return: {_cell(row.second_half, 'pct')} over the first half of the run, \"",
    ),
    "the sectors' alpha shown for SPY's hedge": (
        "{_cell(row.alpha_spy, 'pct')} a year hedged with SPY",
        "{_cell(row.alpha_universe, 'pct')} a year hedged with SPY",
    ),
    "the book kept out of SPY's wealth in the text": (
        "{_cell(row.with_book_wealth, 'num')} times.",
        "{row.spy_wealth:.2f} times.",
    ),
    "the run's period printed backwards": (
        "traded from {first['traded_from']} to {first['traded_to']}, ",
        "traded from {first['traded_to']} to {first['traded_from']}, ",
    ),
    "books without a Sharpe kept quiet": (
        "if row.random_without_sharpe or row.sector_without_sharpe:",
        "if False:",
    ),
    "the random band's turnover shown for the sector-matched one's": (
        "A random book turns over {row.random_turnover:.1f}x a year",
        "A random book turns over {row.sector_turnover:.1f}x a year",
    ),
}

PICK = {
    "a random book taken in rank order": (
        "for k in np.random.default_rng(seed).permutation(len(ranked)):",
        "for k in range(len(ranked)):",
    ),
    "a stock of a random book in two pairs": (
        "        if first[k] not in taken and second[k] not in taken:\n"
        "            taken.update((first[k], second[k]))\n"
        "            picked.append(int(k))\n"
        "            if len(picked) == n:",
        "        if True:\n"
        "            taken.update((first[k], second[k]))\n"
        "            picked.append(int(k))\n"
        "            if len(picked) == n:",
    ),
    "a sector-matched pair of any two sectors": (
        "for k in draw.permutation(np.flatnonzero(codes == code)):",
        "for k in draw.permutation(len(ranked)):",
    ),
    "a stock already placed matched again": (
        "            if first[k] not in taken and second[k] not in taken:\n"
        "                taken.update((first[k], second[k]))\n"
        "                picked.append(int(k))\n"
        "                break",
        "            if first[k] not in taken or second[k] not in taken:\n"
        "                taken.update((first[k], second[k]))\n"
        "                picked.append(int(k))\n"
        "                break",
    ),
    "the month left out of a draw's seed": (
        "seed = [SEED, draw, month]",
        "seed = [SEED, draw]",
    ),
    "the draw's number left out of its seed": (
        "seed = [SEED, draw, month]",
        "seed = [SEED, month]",
    ),
    "a stock without a sector sorted with the others": (
        'known = sectors.fillna("unknown")',
        "known = sectors",
    ),
    "a random book judged on its higher Sharpe": (
        ".min(axis=1)",
        ".max(axis=1)",
    ),
    "a band read at the 95th percentile": (
        "GUARD = 0.983",
        "GUARD = 0.95",
    ),
    "a book without a Sharpe makes the band unreadable": (
        "np.nanquantile(",
        "np.quantile(",
    ),
}

RUN = {
    "a random book's positions not carried into its next book": (
        'current["before"] = held',
        'current["before"] = None',
    ),
    "the bands at another threshold": (
        "threshold = strategies.ENTRY[strategy]",
        "threshold = 0.0",
    ),
    "a random book's pairs miscounted": (
        "pairs_held[draw] += len(pairs)",
        "pairs_held[draw] += 1",
    ),
    "the pairs left without a match counted placed": (
        "left_out[draw] += 0 if selected is None else len(selected) - len(pairs)",
        "left_out[draw] += 0",
    ),
    "a band that skips a draw": (
        "numbers[start : start + chunk]",
        "numbers[start : start + chunk - 1]",
    ),
    "a random book's turnover not kept": (
        'row[hedge], row[f"{hedge}_turnover"] = figures["sharpe"], figures["turnover_year"]',
        'row[hedge], row[f"{hedge}_turnover"] = figures["sharpe"], 0.0',
    ),
}

RULE_TESTS = (  # the cases built by hand: they pin every line above in well under a second each
    "test_sector_factors_are_the_equal_weight_return_of_the_members_of_the_time",
    "test_the_factor_check_recovers_a_planted_alpha",
    "test_the_overlay_is_spy_plus_the_book_and_the_verdict_follows_the_protocol",
)
JUDGED_TESTS = (
    "test_a_book_is_judged_on_its_lower_sharpe_against_both_bands",
    "test_no_verdict_for_a_book_that_is_not_at_the_headline_setting",
)
GRID_TESTS = (
    "test_the_grid_is_the_protocol_s_settings_with_the_headline_first_and_no_verdict",
    *JUDGED_TESTS,
)
TABLE_TESTS = ("test_the_verdict_table_shows_each_book_against_spy_and_both_bands",)
PICK_TESTS = (
    "test_a_random_book_takes_pairs_in_a_random_order_each_stock_once",
    "test_a_sector_matched_book_replaces_each_pair_with_one_of_the_same_two_sectors",
    "test_a_stock_whose_sector_is_not_known_is_a_sector_of_its_own",
    "test_a_book_is_judged_on_its_lower_sharpe_and_a_band_on_its_98_3rd_percentile",
)
RUN_TESTS = (
    "test_both_bands_run_through_the_engine_a_headline_book_does",
    "test_a_band_covers_each_draw_once_in_this_process",
)

if __name__ == "__main__":
    unnoticed = 0
    unnoticed += _runner.check(
        test_assessment, "assessment", {**FACTORS, **OVERLAY, **VERDICT}, ASSESSMENT, "inverted_finder", only=RULE_TESTS
    )
    unnoticed += _runner.check(test_assessment, "assessment", JUDGE, ASSESSMENT, "inverted_finder", only=JUDGED_TESTS)
    unnoticed += _runner.check(test_assessment, "runner", GRID, RUNNER, "inverted_finder", only=GRID_TESTS)
    unnoticed += _runner.check(test_assessment, "backtest_report", VERDICT_TABLE, REPORT, "inverted_finder", only=TABLE_TESTS)
    unnoticed += _runner.check(test_baselines, "baselines", PICK, BASELINES, "inverted_finder", only=PICK_TESTS)
    unnoticed += _runner.check(test_baselines, "baselines", RUN, BASELINES, "inverted_finder", only=RUN_TESTS)
    unnoticed += _runner.check(
        test_strategies, "runner", FRAME, RUNNER, "inverted_finder",
        only=("test_the_equal_weight_universe_is_shown_above_cash_as_spy_is",),
    )
    sys.exit(1 if unnoticed else 0)
