import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from helpers import gbm_returns, make_closes
from inverted_finder import analytics, lagged, report


def _row(**overrides) -> pd.DataFrame:
    base = {
        "rank": 1,
        "ticker_a": "BRO",
        "ticker_b": "KEYS",
        "corr": -0.6956305447781145,
        "corr_prior": -0.15581996147617175,
        "stable": True,
        "n": 126,
        "t_stat": -10.78259608427128,
        "p_value": 1.5767933846635425e-19,
        "significant_sidak": True,
        "corr_first_half": -0.7472541272069344,
        "corr_second_half": -0.6620067820110789,
        "ret_a_recent": -0.0362,
        "ret_b_recent": 0.1317,
    }
    base.update(overrides)
    return pd.DataFrame([base])[analytics.REPORT_COLUMNS]


def _sample(top: int = 4):
    x = gbm_returns(1, 150)
    series = {"AAA": x, "BBB": -x}
    series.update({f"T{k}": gbm_returns(50 + k, 150) for k in range(3)})
    ranking = analytics.rank_inverse_pairs(make_closes(series), lookback=60, min_periods=30)
    return ranking, analytics.select_pairs(ranking.pairs, top=top)


# --- terminal table ---------------------------------------------------------

def test_table_has_header_legend_and_one_row_per_pair():
    ranking, selected = _sample(top=3)

    text = report.format_table(selected, recent=5)
    lines = text.splitlines()

    assert text.isascii()
    assert len(lines) == 2 + 3 + 1 + 3  # header, ruler, rows, blank, 3 legend lines
    assert lines[0].split()[:7] == ["#", "A", "B", "corr", "prior", "stab", "n"]
    assert lines[0].split()[-2:] == ["ret_A(5d)", "ret_B(5d)"]
    for line in lines[2:5]:
        assert len(line.split()) == 14


def test_table_formats_values():
    text = report.format_table(_row(), recent=5)

    row = text.splitlines()[2].split()
    assert row == [
        "1", "BRO", "KEYS", "-0.696", "-0.156", "yes", "126", "-10.78", "1.6e-19",
        "yes", "-0.747", "-0.662", "-3.6%", "+13.2%",
    ]


def test_table_shows_n_a_for_missing_values():
    text = report.format_table(
        _row(corr_prior=np.nan, p_value=np.nan, ret_a_recent=np.nan, stable=False, significant_sidak=False),
        recent=1,
    )

    row = text.splitlines()[2].split()
    assert row[4] == "n/a"
    assert row[5] == "no"
    assert row[8] == "n/a"
    assert row[9] == "no"
    assert row[12] == "n/a"


def test_table_p_value_formats():
    def p_value_of(value: float) -> str:
        return report.format_table(_row(p_value=value), recent=5).splitlines()[2].split()[8]

    assert p_value_of(0.0) == "0"
    assert p_value_of(4.095e-07) == "4.1e-07"
    assert p_value_of(0.0123) == "0.012"
    assert p_value_of(1.0) == "1.000"


def test_table_columns_align_with_long_tickers():
    text = report.format_table(_row(ticker_a="VERYLONG"), recent=5)

    header, row = text.splitlines()[0], text.splitlines()[2]
    # Numbers are right-aligned, so the header and the value must end together.
    assert header.index("corr") + len("corr") == row.index("-0.696") + len("-0.696")
    assert header.index("A") == row.index("VERYLONG")


def test_table_says_so_when_no_pair_qualifies():
    empty = pd.DataFrame(columns=analytics.REPORT_COLUMNS)

    text = report.format_table(empty, recent=5)

    assert text == "No pairs qualify with these settings."


# --- summary footer ---------------------------------------------------------

def test_summary_states_pairs_tested_windows_and_sidak_threshold():
    ranking, selected = _sample()

    lines = report.summary_lines(ranking, selected, qualifying=9, out_path="data/x.csv")

    assert lines[0] == "Pairs tested: 10 across 5 tickers"
    assert lines[2].startswith(f"Sidak threshold for 10 tests: p < {ranking.sidak_alpha:.2e}")
    assert f"|corr| >= {ranking.sidak_min_abs_corr:.3f}" in lines[2]
    assert lines[3] == (
        f"Ranking window: {ranking.window_start:%Y-%m-%d} to {ranking.window_end:%Y-%m-%d} (60 daily returns)"
    )
    assert lines[4] == (
        f"Prior window for stab: {ranking.prior_start:%Y-%m-%d} to {ranking.prior_end:%Y-%m-%d} (60 daily returns)"
    )
    assert lines[5] == "Showing 4 of 9 qualifying pairs; CSV written to data/x.csv"


def test_summary_lists_excluded_and_skipped():
    ranking, selected = _sample()
    ranking = replace(ranking, excluded=["AES", "VYLR"], pairs_untested=7)

    lines = report.summary_lines(ranking, selected, qualifying=9)

    assert lines[0] == (
        "Pairs tested: 10 across 5 tickers; 7 skipped, too little overlap; "
        "excluded, too few returns in the window: AES, VYLR"
    )
    assert lines[5] == "Showing 4 of 9 qualifying pairs"


def test_summary_without_tested_pairs_says_so():
    ranking, _ = _sample()
    ranking = replace(ranking, pairs_tested=0, sidak_alpha=0.05, sidak_min_abs_corr=float("nan"))
    empty = pd.DataFrame(columns=analytics.REPORT_COLUMNS)

    lines = report.summary_lines(ranking, empty, qualifying=0)

    assert lines[2] == "Sidak threshold: n/a, no pair could be tested"
    assert "nan" not in "\n".join(lines)


def test_summary_explains_a_short_or_missing_prior_window():
    ranking, selected = _sample()

    shorter = report.summary_lines(replace(ranking, prior_returns=40), selected, qualifying=9)
    assert shorter[4].endswith("(40 daily returns, shorter than the ranking window)")

    none = report.summary_lines(
        replace(ranking, prior_start=None, prior_end=None, prior_returns=0), selected, qualifying=9
    )
    assert none[4] == "Prior window for stab: none, not enough history"


# --- CSV --------------------------------------------------------------------

def test_write_csv_round_trips_and_creates_parents(tmp_path):
    _, selected = _sample()
    path = tmp_path / "nested" / "dir" / "pairs.csv"

    written = report.write_csv(selected, path)

    assert written == path
    assert path.exists()
    back = pd.read_csv(path, encoding="utf-8")
    assert list(back.columns) == analytics.REPORT_COLUMNS
    assert back["rank"].dtype.kind == "i"
    assert back["n"].dtype.kind == "i"
    assert back["rank"].tolist() == [1, 2, 3, 4]
    assert np.allclose(back["corr"], selected["corr"])
    assert back["stable"].tolist() == selected["stable"].tolist()
    assert back["ticker_a"].tolist() == selected["ticker_a"].tolist()


def test_write_csv_keeps_full_precision(tmp_path):
    path = tmp_path / "pairs.csv"

    report.write_csv(_row(), path)
    back = pd.read_csv(path)

    assert back["corr"].iloc[0] == pytest.approx(-0.6956305447781145)
    assert back["p_value"].iloc[0] == pytest.approx(1.5767933846635425e-19)


def test_write_csv_empty_writes_header_only(tmp_path):
    path = tmp_path / "pairs.csv"

    report.write_csv(pd.DataFrame(columns=analytics.REPORT_COLUMNS), path)
    content = path.read_text(encoding="utf-8")

    assert content.splitlines() == [",".join(analytics.REPORT_COLUMNS)]
    assert pd.read_csv(path).empty


def test_inverse_table_fits_a_normal_terminal():
    ranking, selected = _sample(top=25)

    text = report.format_table(selected, recent=5)

    assert text.isascii()
    assert max(len(line) for line in text.splitlines()) <= 120


def test_scan_files_are_replaced_whole(tmp_path):
    out = tmp_path / "pairs.csv"
    closes = make_closes({"A": gbm_returns(1, 5)})
    first, second = _row(), _row(ticker_b="OTHER", corr=-0.5)

    report.write_full_results(first, first, closes, out, analytics.REPORT_COLUMNS, {"mode": "inverse"})
    report.write_full_results(second, second, closes, out, analytics.REPORT_COLUMNS, {"mode": "inverse", "n": 2})
    report.write_csv(second, out, analytics.REPORT_COLUMNS)

    assert not list(tmp_path.glob("*.tmp"))  # written through a temporary file, then swapped in
    assert pd.read_csv(out)["ticker_b"].tolist() == ["OTHER"]
    assert pd.read_csv(out.with_suffix(".all.csv"))["ticker_b"].tolist() == ["OTHER"]
    assert json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))["n"] == 2


# --- delayed mode -----------------------------------------------------------

def _lagged_sample(top: int = 3):
    leader = gbm_returns(1, 150, vol=0.01)
    follower = gbm_returns(8, 150, vol=0.0044)
    follower[3:] += 0.9 * leader[:-3]
    series = {"LEAD": leader, "FOLL": follower}
    series.update({f"T{k}": gbm_returns(50 + k, 150) for k in range(3)})
    ranking = lagged.rank_lagged_pairs(make_closes(series), lookback=60, max_lag=5, min_periods=30)
    qualifying = lagged.select_pairs(ranking.pairs, min_abs_corr=0.3)
    return ranking, qualifying.head(top), qualifying


def _lagged_row(**overrides) -> pd.DataFrame:
    base = {
        "rank": 1, "leader": "PCAR", "follower": "MRVL", "lag_days": 1, "strength": 0.396,
        "corr_lag": -0.396, "corr_lag_rank": -0.4001, "corr_same_day": 0.30,
        "corr_same_day_rank": 0.25, "corr_reverse": 0.05, "corr_reverse_rank": 0.02,
        "corr_lag_prior": -0.132, "corr_lag_prior_rank": -0.132, "stable": True, "sign_flip": True,
        "n": 125, "t_stat": -4.7, "p_value": 3.74e-06, "significant_sidak": False,
        "ret_leader_recent": 0.01, "ret_follower_recent": -0.02,
    }
    base.update(overrides)
    return pd.DataFrame([base])[lagged.LAG_COLUMNS]


def test_lagged_table_has_header_legend_and_one_row_per_pair():
    ranking, selected, _ = _lagged_sample(top=2)

    text = report.format_lagged_table(selected)
    lines = text.splitlines()

    assert text.isascii()
    assert len(lines) == 2 + 2 + 1 + 6  # header, ruler, rows, blank, 6 legend lines
    assert max(len(line) for line in lines) <= 120
    assert lines[0].split() == report._LAG_HEADERS
    for line in lines[2:4]:
        assert len(line.split()) == 15
    assert lines[2].split()[:5] == ["1", "LEAD", "FOLL", "3", "0.916"]


def test_lagged_table_formats_values():
    text = report.format_lagged_table(_lagged_row())

    assert text.splitlines()[2].split() == [
        "1", "PCAR", "MRVL", "1", "0.396", "-0.396", "-0.400", "+0.250", "+0.020", "-0.132",
        "yes", "yes", "125", "3.7e-06", "no",
    ]


def test_lagged_table_robust_columns_follow_the_strength_rule():
    clash = report.format_lagged_table(_lagged_row(corr_same_day_rank=-0.4, corr_reverse_rank=float("nan")))
    row = clash.splitlines()[2].split()

    assert row[7] == "0.000"  # Pearson and rank disagree: no robust same-day link, so no sign
    assert row[8] == "n/a"
    assert report.format_lagged_table(pd.DataFrame(columns=lagged.LAG_COLUMNS)) == "No pairs qualify with these settings."


def test_lagged_summary_states_tests_sidak_chance_and_persistence():
    ranking, shown, qualifying = _lagged_sample(top=2)

    lines = report.lagged_summary_lines(ranking, shown, qualifying, base=4, chance=9.0, min_abs_corr=0.3, out_path="x.csv")

    assert lines[0] == "Delayed pairs: 100 leader-follower-lag correlations tested (lags 1 to 5) across 5 tickers"
    assert lines[1] == (
        f"Median of each pair's best strength: {ranking.median_strength:.3f} | Sidak threshold for 100 tests: "
        f"p < 5.13e-04 (about |rank corr| >= {ranking.sidak_min_abs_corr:.3f}); "
        f"{int(qualifying['significant_sidak'].sum())} of the {len(qualifying)} qualifying pairs clear it"
    )
    assert lines[2] == (
        "Chance check: 4 pairs pass the strength 0.30 and edge filters; about 9.0 would pass in a copy "
        "of the same returns with no timing link between tickers"
    )
    counts = shown["leader"].value_counts()
    leaders = f"{len(counts)} distinct leaders, most frequent {counts.index[0]} ({int(counts.iloc[0])} rows)"
    assert re.match(
        rf"Of the 2 shown: stable \d+ \(50% by chance\); same sign and prior strength >= 0\.20: \d+ "
        rf"\(at most about [\d.]+ by chance\); {re.escape(leaders)}",
        lines[3],
    )
    assert lines[4].startswith("Ranking window: ") and lines[5].startswith("Prior window for stab: ")
    assert lines[6] == f"Showing 2 of {len(qualifying)} qualifying pairs; CSV written to x.csv"


def test_lagged_summary_says_when_the_chance_check_is_skipped():
    ranking, shown, qualifying = _lagged_sample(top=1)

    lines = report.lagged_summary_lines(ranking, shown, qualifying, base=1, chance=None, min_abs_corr=0.3, out_path=None)

    assert lines[2] == "Chance check: skipped, fewer than 10 tickers (the copy would reuse the pair's own returns)"


def test_lagged_summary_without_shown_pairs_has_no_nan():
    ranking, _, qualifying = _lagged_sample(top=0)
    empty = pd.DataFrame(columns=lagged.LAG_COLUMNS)

    lines = report.lagged_summary_lines(ranking, empty, qualifying, base=4, chance=9.0, min_abs_corr=None, out_path=None)

    assert "nan" not in "\n".join(lines)
    assert lines[2] == (
        "Chance check: 4 pairs pass the strength and edge filters; about 9.0 would pass in a copy of "
        "the same returns with no timing link between tickers"
    )
    assert lines[3] == (
        "Of the 0 shown: stable 0 (50% by chance); same sign and prior strength >= 0.20: 0 "
        "(at most about 0.0 by chance)"
    )
    assert lines[6] == f"Showing 0 of {len(qualifying)} qualifying pairs"


def test_lagged_persistence_chance_uses_the_prior_windows_overlap():
    ranking, shown, _ = _lagged_sample(top=1)
    assert shown["n"].iloc[0] == 57  # 60 returns less the lag of 3
    short_history = replace(ranking, prior_returns=15)  # the prior window holds only 12 shared returns

    lines = report.lagged_summary_lines(short_history, shown, shown, base=1, chance=0.0, min_abs_corr=0.3, out_path=None)

    # Over 12 returns a noise correlation clears 0.20 far more often than over 57 (0.27 against 0.07).
    assert "same sign and prior strength >= 0.20: 1 (at most about 0.3 by chance)" in lines[3]


def test_lagged_csv_round_trips_with_the_lagged_columns(tmp_path):
    _, selected, _ = _lagged_sample(top=2)
    path = tmp_path / "lagged.csv"

    report.write_csv(selected, path, lagged.LAG_COLUMNS)
    back = pd.read_csv(path)

    assert list(back.columns) == lagged.LAG_COLUMNS
    assert back["rank"].dtype.kind == "i" and back["lag_days"].dtype.kind == "i"
    assert back["leader"].tolist() == selected["leader"].tolist()
