"""Break one line of the pairs rule at a time, in `inverted_finder/strategies.py`
or `inverted_finder/backtest_report.py`, and check that a test in
`tests/test_pairs_rule.py` notices each break.

    python tests/mutations/pairs_mutations.py

Exit status 0 when every break is noticed.
"""
import sys

import _runner
import test_pairs_rule

STRATEGIES = _runner.ROOT / "inverted_finder" / "strategies.py"
REPORT = _runner.ROOT / "inverted_finder" / "backtest_report.py"

RULE = {
    "long the higher stock, short the lower": (
        "            return 1.0  # the first stock is the lower one: long it, short the second",
        "            return -1.0",
    ),
    "the short side opened the same way as the long one": (
        "            return -1.0\n    return state",
        "            return 1.0\n    return state",
    ),
    "the entry level itself traded": (
        "        if read < -entry:",
        "        if read <= -entry:",
    ),
    "the other entry level itself traded": (
        "        if read > entry:",
        "        if read >= entry:",
    ),
    "never closed at the mean": (
        "    if (state > 0.0 and read >= 0.0) or (state < 0.0 and read <= 0.0):",
        "    if False:",
    ),
    "closed on the wrong side of its mean": (
        "    if (state > 0.0 and read >= 0.0) or (state < 0.0 and read <= 0.0):",
        "    if (state > 0.0 and read <= 0.0) or (state < 0.0 and read >= 0.0):",
    ),
    "closed only beyond the entry level again": (
        "    if (state > 0.0 and read >= 0.0) or (state < 0.0 and read <= 0.0):",
        "    if (state > 0.0 and read >= entry) or (state < 0.0 and read <= -entry):",
    ),
    "sigma of the window in population form": (
        "            z = spread / spread[:window].std(ddof=1)",
        "            z = spread / spread[:window].std()",
    ),
    "sigma measured over the month as well": (
        "            z = spread / spread[:window].std(ddof=1)",
        "            z = spread / spread.std(ddof=1)",
    ),
    "prices divided by the last close, not the window mean": (
        "            spread = closes[:, first] / closes[:window, first].mean() - closes[:, second] / closes[:window, second].mean()",
        "            spread = closes[:, first] / closes[window - 1, first] - closes[:, second] / closes[window - 1, second]",
    ),
    "the formation close not read": (
        "        for t in range(sessions):  # the formation close, then the closes of d_1..d_(T-1)",
        "        for t in range(1, sessions):  # the formation close left out",
    ),
    "every close read one session late": (
        "            was, state = state, _after(state, z[window - 1 + t], entry)",
        "            was, state = state, _after(state, z[window + t], entry)",
    ),
    "a position handed on ignored": (
        "        state, entries, exits = earlier.get(key, 0.0), 0, 0",
        "        state, entries, exits = 0.0, 0, 0",
    ),
    "nothing handed on": (
        "            held[key] = state",
        "            pass",
    ),
    "one leg only": (
        "            rows[t, first], rows[t, second] = state, -state",
        "            rows[t, first], rows[t, second] = state, 0.0 * state",
    ),
    "exits counted as entries": (
        "        extra[\"entries\"].append(entries)",
        "        extra[\"entries\"].append(exits)",
    ),
    "sessions held counted on one side only": (
        "        extra[\"sessions\"].append(int((rows[:, first] != 0.0).sum()))",
        "        extra[\"sessions\"].append(int((rows[:, first] > 0.0).sum()))",
    ),
    "every pair-month reported closed at the last close": (
        "        extra[\"at_end\"].append(\"open\" if key in held else \"closed\")",
        "        extra[\"at_end\"].append(\"closed\")",
    ),
}

PLAN = {
    "close: held from the next open instead": (
        "            plan.intervals.append(((t, backtest.CLOSE), (t + 1, backtest.CLOSE), row))",
        "            plan.intervals.append(((t + 1, backtest.OPEN), (t + 1, backtest.CLOSE), row))",
    ),
    "close: held one session longer": (
        "            plan.intervals.append(((t, backtest.CLOSE), (t + 1, backtest.CLOSE), row))",
        "            plan.intervals.append(((t, backtest.CLOSE), (t + 2, backtest.CLOSE), row))",
    ),
    "open: the night of what was held dropped": (
        "    if (carried - kept).any():",
        "    if False:",
    ),
    "open: a position that goes on not held over its last night": (
        "            if going.get((first, second)) == way:",
        "            if False:",
    ),
    "a stock that goes on holding taken for its pair going on": (
        "            if going.get((first, second)) == way:",
        "            if held.rows[0, place[first]] == way:",
    ),
    "open: a pair that goes on the other way taken for going on": (
        "            if going.get((first, second)) == way:",
        "            if going.get((first, second)):",
    ),
    "open: a position that goes on starting at the open, its night lost": (
        "            start = (0, backtest.CLOSE) if t == 0 and kept[first] != 0.0 else (t + 1, backtest.OPEN)",
        "            start = (t + 1, backtest.OPEN)",
    ),
    "open: a holding ended an open early": (
        "            end = (stop + 2, backtest.OPEN) if stop + 1 < sessions else (sessions, backtest.CLOSE)",
        "            end = (stop + 1, backtest.OPEN) if stop + 1 < sessions else (sessions, backtest.CLOSE)",
    ),
    "open: a position that goes on closed and reopened at the first open": (
        "        plan.events.append(((t + 1, backtest.OPEN), row))",
        "        plan.events.append(((t + 1, backtest.OPEN), row if t else np.where(kept != 0.0, 0.0, row)))",
    ),
    "open: one leg of a holding": (
        "            row[first], row[second] = state[t], -state[t]",
        "            row[first], row[second] = state[t], 0.0 * state[t]",
    ),
    "a stock the book cannot trade looked up all the same": (
        "        if first in place and second in place:",
        "        if first in place or second in place:",
    ),
    "a book not told what the one before held": (
        "        current = pairs_rule(book, month, pairs, entry, before)",
        "        current = pairs_rule(book, month, pairs, entry)",
    ),
    "a plan built without the book before": (
        "        plans.append(pairs_plan(book, month, current, before, execution))",
        "        plans.append(pairs_plan(book, month, current, None, execution))",
    ),
}

REPORT_LINES = {
    "the rule's entry shown as a threshold": (
        "        if result.strategy == \"pairs\"\n",
        "        if False\n",
    ),
    "the left-out correlation shown as 0.99": (
        "        f\"{formation.SAME_ISSUER:g} correlation left out\"",
        "        f\"{0.99:g} correlation left out\"",
    ),
    "the pairs strategy given the inverse summary": (
        '        summary = {"delayed": _delayed_summary, "inverse": _inverse_summary, "pairs": _pairs_summary}[result.strategy]',
        '        summary = {"delayed": _delayed_summary, "inverse": _inverse_summary, "pairs": _inverse_summary}[result.strategy]',
    ),
    "the summaries left out": (
        "        lines.extend(summary(result))",
        "        pass",
    ),
    "exits counted as entries": (
        "        f\"  {int(pairs['entries'].sum())} entries in {len(pairs)} pair-months; a position held on \"",
        "        f\"  {int(pairs['exits'].sum())} entries in {len(pairs)} pair-months; a position held on \"",
    ),
    "the sessions held counted over every pair-month": (
        "        f\"{pairs['sessions'].sum() / pair_sessions:.0%} of the pair-sessions\",",
        "        f\"{len(pairs) / pair_sessions:.0%} of the pair-sessions\",",
    ),
    "the pair-sessions counted without the books' lengths": (
        "    pair_sessions = sum(len(book.traded) * int(selected.get(book.formed_on, 0)) for book in result.books)",
        "    pair_sessions = sum(int(selected.get(book.formed_on, 0)) for book in result.books)",
    ),
    "the share held at the last close counted closed": (
        "        f\"  held at the last close of their book: {(at_end == 'open').mean():.0%} of the pair-months\",",
        "        f\"  held at the last close of their book: {(at_end == 'closed').mean():.0%} of the pair-months\",",
    ),
    "every held pair counted as carried on": (
        "    again = [row.formed_on in later and (row.first, row.second) in chosen[later[row.formed_on]] for row in rows]",
        "    again = [row.formed_on in later for row in rows]",
    ),
}

RULE_TESTS = (  # the cases built by hand: they pin every line above in well under a second each
    "test_the_rule_opens_beyond_two_sigmas_and_closes_back_through_its_mean",
    "test_a_pair_is_traded_on_the_spread_of_its_closes",
    "test_under_the_close_execution_a_pairs_position_earns_from_close_to_close",
    "test_under_the_open_execution_a_pairs_position_is_held_open_to_open",
    "test_a_position_held_at_a_month_end_goes_on_uncharged_when_the_pair_is_selected_again",
    "test_a_spread_that_never_comes_back_is_closed_at_the_month_end_and_its_loss_counted",
    "test_the_next_book_reads_the_last_close_and_can_close_the_position_there",
    "test_a_stock_the_next_book_cannot_trade_is_closed_where_that_book_starts",
    "test_a_stock_of_a_carried_pair_that_is_in_a_new_pair_keeps_its_night_and_the_new_pair_starts_at_the_open",
    "test_a_carried_pair_that_the_next_book_reverses_earns_its_last_night_the_old_way_and_is_turned_over",
)
REPORT_TESTS = (
    "test_the_pairs_report_says_how_it_enters_and_what_the_rule_did",
    "test_the_pairs_summary_counts_what_became_of_the_positions_held_at_a_month_end",
)

if __name__ == "__main__":
    unnoticed = 0
    for attribute, breaks, path, only in (
        ("strategies", {**RULE, **PLAN}, STRATEGIES, RULE_TESTS),
        ("backtest_report", REPORT_LINES, REPORT, REPORT_TESTS),
    ):
        unnoticed += _runner.check(test_pairs_rule, attribute, breaks, path, "inverted_finder", only=only)
    sys.exit(1 if unnoticed else 0)
