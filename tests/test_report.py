from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from helpers import gbm_returns, make_closes
from inverted_finder import analytics, report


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
