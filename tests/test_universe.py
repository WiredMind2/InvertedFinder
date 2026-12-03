import pandas as pd
import pytest

from inverted_finder import config, universe

SP500_HTML = """
<html><body><table class="wikitable">
<thead><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>Date added</th></tr></thead>
<tbody>
<tr><td>MMM</td><td>3M</td><td>Industrials</td><td>1957-03-04</td></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td><td>2010-01-01</td></tr>
</tbody></table></body></html>
"""


def _constituent_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Symbol": ["MMM", "BRK.B"],
            "Security": ["3M", "Berkshire Hathaway"],
            "GICS Sector": ["Industrials", "Financials"],
            "Date added": ["1957-03-04", "2010-01-01"],
        }
    )


class _FakeResponse:
    def __init__(self, text: str, status: int = 200):
        self.text = text
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def sp500_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SP500_CACHE", tmp_path / "sp500.csv")
    monkeypatch.setattr(config, "SP500_SNAPSHOT", tmp_path / "snapshot.txt")
    return tmp_path


# --- ticker lists -----------------------------------------------------------

def test_parse_ticker_list_uppercases_and_dedupes():
    assert universe.parse_ticker_list("AAPL, msft,,AAPL") == ["AAPL", "MSFT"]


def test_parse_ticker_list_accepts_newlines_and_keeps_yahoo_format():
    assert universe.parse_ticker_list(" aapl \n MSFT\n\nBRK-B, VOD.L") == [
        "AAPL", "MSFT", "BRK-B", "VOD.L"
    ]


def test_load_tickers_file_cleans_header_comments_and_duplicates(tmp_path):
    path = tmp_path / "list.csv"
    path.write_text(
        "Ticker,Name\n# a comment\naapl, Apple Inc.\n\nMSFT\n\naapl, Apple again\n",
        encoding="utf-8",
    )
    assert universe.load_tickers_file(path) == ["AAPL", "MSFT"]


def test_load_tickers_file_without_header_keeps_every_row(tmp_path):
    path = tmp_path / "tickers.txt"
    path.write_text("xom\njpm\n", encoding="utf-8")
    assert universe.load_tickers_file(path) == ["XOM", "JPM"]


# --- S&P 500 table ----------------------------------------------------------

def test_parse_sp500_tables_picks_the_constituent_table():
    other = pd.DataFrame({"vteS&P 500 companies": ["x"], "vteS&P 500 companies.1": ["y"]})
    table = universe.parse_sp500_tables([other, _constituent_table()])
    assert list(table.columns) == ["Symbol", "Security", "GICS Sector", "Date added"]
    assert table["Symbol"].tolist() == ["MMM", "BRK.B"]


def test_parse_sp500_tables_rejects_unknown_layout():
    with pytest.raises(ValueError, match="constituent table"):
        universe.parse_sp500_tables([pd.DataFrame({"a": [1]})])


def test_to_yahoo_symbol_converts_class_shares_only():
    assert universe.to_yahoo_symbol("BRK.B") == "BRK-B"
    assert universe.to_yahoo_symbol(" bf.b ") == "BF-B"
    assert universe.to_yahoo_symbol("AAPL") == "AAPL"


def test_fetch_sp500_table_parses_html_and_caches(sp500_env, monkeypatch):
    seen = {}

    def fake_get(url, headers=None, timeout=None):
        seen.update(url=url, headers=headers, timeout=timeout)
        return _FakeResponse(SP500_HTML)

    monkeypatch.setattr(universe.requests, "get", fake_get)
    table = universe.fetch_sp500_table()
    assert table["Symbol"].tolist() == ["MMM", "BRK.B"]
    assert list(table.columns) == ["Symbol", "Security", "GICS Sector", "Date added"]
    cached = pd.read_csv(sp500_env / "sp500.csv", dtype=str)
    assert cached["Symbol"].tolist() == ["MMM", "BRK.B"]
    assert seen["url"] == config.SP500_URL
    assert seen["headers"] == {"User-Agent": config.USER_AGENT}


def test_load_sp500_fetches_and_converts(sp500_env, monkeypatch):
    calls = []

    def fake_fetch():
        calls.append(1)
        return _constituent_table()

    monkeypatch.setattr(universe, "fetch_sp500_table", fake_fetch)
    assert universe.load_sp500() == ["MMM", "BRK-B"]
    assert calls == [1]


def test_load_sp500_prefers_the_cache_until_refreshed(sp500_env, monkeypatch):
    calls = []

    def fake_fetch():
        calls.append(1)
        return _constituent_table()

    monkeypatch.setattr(universe, "fetch_sp500_table", fake_fetch)
    config.SP500_CACHE.write_text("Symbol,Security\nBRK.B,Berkshire\n", encoding="utf-8")
    assert universe.load_sp500() == ["BRK-B"]
    assert calls == []
    assert universe.load_sp500(refresh=True) == ["MMM", "BRK-B"]
    assert calls == [1]


def test_load_sp500_falls_back_to_snapshot_when_download_fails(sp500_env, monkeypatch):
    config.SP500_SNAPSHOT.write_text(
        "# fetched 2026-12-03 from https://en.wikipedia.org/wiki/List_of_S%26P_500_companies\n"
        "MMM\nBRK-B\n",
        encoding="utf-8",
    )

    def failing_fetch():
        raise ConnectionError("boom")

    monkeypatch.setattr(universe, "fetch_sp500_table", failing_fetch)
    with pytest.warns(UserWarning, match="snapshot from 2026-12-03"):
        assert universe.load_sp500() == ["MMM", "BRK-B"]
    assert not config.SP500_CACHE.exists()


def test_damaged_cache_is_ignored_and_the_list_fetched_again(sp500_env, monkeypatch):
    config.SP500_CACHE.write_text("Symbol,Security\n,Apple\n", encoding="utf-8")
    monkeypatch.setattr(universe, "fetch_sp500_table", lambda: _constituent_table())

    with pytest.warns(UserWarning, match="damaged S&P 500 cache"):
        assert universe.load_sp500() == ["MMM", "BRK-B"]


def test_cache_without_a_symbol_column_is_fetched_again(sp500_env, monkeypatch):
    config.SP500_CACHE.write_text("Ticker,Security\nAAPL,Apple\n", encoding="utf-8")
    monkeypatch.setattr(universe, "fetch_sp500_table", lambda: _constituent_table())

    with pytest.warns(UserWarning, match="damaged S&P 500 cache"):
        assert universe.load_sp500() == ["MMM", "BRK-B"]


def test_damaged_cache_and_no_network_fall_back_to_snapshot(sp500_env, monkeypatch):
    config.SP500_CACHE.write_text("garbage", encoding="utf-8")
    config.SP500_SNAPSHOT.write_text("# fetched 2026-12-03 from x\nMMM\n", encoding="utf-8")

    def failing_fetch():
        raise ConnectionError("offline")

    monkeypatch.setattr(universe, "fetch_sp500_table", failing_fetch)
    with pytest.warns(UserWarning) as recorded:
        assert universe.load_sp500() == ["MMM"]
    messages = [str(warning.message) for warning in recorded]
    assert any("damaged S&P 500 cache" in message for message in messages)
    assert any("snapshot from 2026-12-03" in message for message in messages)


def test_committed_snapshot_is_usable(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SP500_CACHE", tmp_path / "no-cache.csv")

    def failing_fetch():
        raise ConnectionError("offline")

    monkeypatch.setattr(universe, "fetch_sp500_table", failing_fetch)
    with pytest.warns(UserWarning, match=r"snapshot from \d{4}-\d{2}-\d{2}"):
        symbols = universe.load_sp500()
    assert 450 <= len(symbols) <= 550
    assert len(set(symbols)) == len(symbols)
    assert all(s == s.upper() for s in symbols)
    assert {"BRK-B", "BF-B"} <= set(symbols)
