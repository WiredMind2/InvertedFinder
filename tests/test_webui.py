import io
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import run_ui
from helpers import gbm_returns, make_closes
from inverted_finder import analytics, lagged, report, webui

HOST = "127.0.0.1:8765"


def _market():
    """Five tickers: FOLL follows LEAD by three days, NEG moves against LEAD."""
    leader = gbm_returns(1, 150, vol=0.01)
    follower = gbm_returns(8, 150, vol=0.0044)
    follower[3:] += 0.9 * leader[:-3]
    return {"LEAD": leader, "FOLL": follower, "NEG": -leader, "T0": gbm_returns(50, 150), "T1": gbm_returns(51, 150)}


def _window(start, end, returns):
    return {"start": f"{start:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}", "returns": returns}


def _write_scan(folder, name: str, mode: str, tickers: dict, generated_at="2026-12-03T21:01:00-05:00"):
    return _write_scan_of(folder, name, mode, make_closes(tickers), generated_at)


def _write_scan_of(folder, name: str, mode: str, closes, generated_at: str, **settings):
    """What `run_scan.py` leaves for one run, built without the network."""
    if mode == "lagged":
        ranking = lagged.rank_lagged_pairs(closes, lookback=60, min_periods=30)
        qualifying = lagged.select_pairs(ranking.pairs)
        columns = lagged.LAG_COLUMNS
        tested = ranking.correlations_tested
    else:
        ranking = analytics.rank_inverse_pairs(closes, lookback=60, min_periods=30)
        qualifying = analytics.select_pairs(ranking.pairs)
        columns = analytics.REPORT_COLUMNS
        tested = ranking.pairs_tested
    meta = {
        "mode": mode,
        "generated_at": generated_at,
        "settings": {
            "universe": "tickers", "lookback": 60, "min_abs_corr": 0.3 if mode == "lagged" else 0.0, **settings,
        },
        "windows": {
            "ranking": _window(ranking.window_start, ranking.window_end, ranking.window_returns),
            "prior": _window(ranking.prior_start, ranking.prior_end, ranking.prior_returns),
        },
        "tested": {"count": tested, "skipped": 0, "retained_tickers": ranking.retained, "excluded_tickers": []},
        "sidak_alpha": ranking.sidak_alpha,
        "qualifying": len(qualifying),
        "shown": min(25, len(qualifying)),
    }
    return report.write_full_results(ranking.pairs, qualifying, closes, folder / f"{name}.csv", columns, meta)


@pytest.fixture
def scans(tmp_path):
    _write_scan(tmp_path, "inverse_pairs", "inverse", _market())
    _write_scan(tmp_path, "lagged_pairs", "lagged", _market(), generated_at="2026-12-03T22:00:00-05:00")
    return tmp_path


def _pairs(browser, **query):
    return json.loads(browser.respond("GET", "/api/pairs", query, host=HOST).body)


# --- scans on disk -----------------------------------------------------------

def test_scans_are_listed_newest_first_with_their_files(scans):
    found = webui.Browser(scans, port=8765).scans()

    assert [scan.name for scan in found] == ["lagged_pairs", "inverse_pairs"]
    assert [scan.meta["mode"] for scan in found] == ["lagged", "inverse"]
    assert found[0].all_path == scans / "lagged_pairs.all.csv"
    assert found[0].closes_path == scans / "lagged_pairs.closes.csv"
    assert found[0].meta["qualifying"] >= 1


def test_a_scan_being_rewritten_or_without_readable_settings_is_left_out(scans):
    settings = scans / "inverse_pairs.meta.json"
    later = settings.stat().st_mtime + 10  # a new run has rewritten the pairs, not yet the settings
    os.utime(scans / "inverse_pairs.all.csv", (later, later))
    (scans / "broken.meta.json").write_text("{not json", encoding="utf-8")
    (scans / "wrong_mode.meta.json").write_text(json.dumps({"mode": "sideways", "files": {}}), encoding="utf-8")
    (scans / "escape.meta.json").write_text(  # a settings file may not reach outside the folder
        json.dumps({"mode": "inverse", "files": {"all": "../README.md"}}), encoding="utf-8"
    )

    assert [scan.name for scan in webui.Browser(scans, port=8765).scans()] == ["lagged_pairs"]


def test_a_scan_being_replaced_says_so_instead_of_vanishing(scans):
    later = (scans / "inverse_pairs.meta.json").stat().st_mtime + 10
    os.utime(scans / "inverse_pairs.all.csv", (later, later))
    browser = webui.Browser(scans, port=8765)

    response = browser.respond("GET", "/api/pairs", {"scan": "inverse_pairs"}, host=HOST)
    assert response.status == 404
    assert json.loads(response.body)["error"] == "the scan inverse_pairs is being replaced by a new run; reload in a moment"
    response = browser.respond("GET", "/api/pairs", {"scan": "nope"}, host=HOST)
    assert json.loads(response.body)["error"] == "unknown scan: nope"


def test_a_folder_without_scans_lists_nothing(tmp_path):
    assert webui.Browser(tmp_path, port=8765).scans() == []


def test_the_listing_says_what_is_on_disk(scans):
    listing = json.loads(webui.Browser(scans, port=8765).respond("GET", "/api/scans", {}, host=HOST).body)

    assert [entry["name"] for entry in listing] == ["lagged_pairs", "inverse_pairs"]
    assert listing[0]["mode"] == "lagged" and listing[0]["generated_at"] == "2026-12-03T22:00:00-05:00"
    assert listing[0]["pairs"] == 10 and listing[0]["has_closes"] is True
    assert listing[0]["meta"]["windows"]["ranking"]["returns"] == 60


# --- the table ---------------------------------------------------------------

def test_pairs_come_in_the_scan_order_and_can_be_paged(scans):
    browser = webui.Browser(scans, port=8765)

    page = _pairs(browser, scan="inverse_pairs")
    assert page["total"] == 10 and len(page["rows"]) == 10
    assert (page["rows"][0]["ticker_a"], page["rows"][0]["ticker_b"]) == ("LEAD", "NEG")  # most negative first
    assert page["rows"][0]["corr"] < -0.8

    window = _pairs(browser, scan="inverse_pairs", offset="3", limit="4")
    assert window["total"] == 10 and len(window["rows"]) == 4
    assert [row["ticker_b"] for row in window["rows"]] == [row["ticker_b"] for row in page["rows"][3:7]]
    assert set(window["rows"][0]) >= {"ticker_a", "ticker_b", "corr", "qualifying"}


def test_search_filters_and_flags_narrow_the_table(scans):
    browser = webui.Browser(scans, port=8765)
    everything = pd.read_csv(scans / "inverse_pairs.all.csv")

    assert _pairs(browser, scan="inverse_pairs", q="t0")["total"] == 4  # T0 against the four others, any case
    kept = _pairs(browser, scan="inverse_pairs", **{"flag.qualifying": "1"})
    assert kept["total"] == int(everything["qualifying"].sum())
    assert all(row["corr"] <= 0 for row in kept["rows"])
    strong = _pairs(browser, scan="inverse_pairs", **{"max.corr": "-0.5"})
    assert [row["ticker_b"] for row in strong["rows"]] == ["NEG"] and strong["total"] == 1
    stable = _pairs(browser, scan="inverse_pairs", **{"flag.stable": "true"})
    assert stable["rows"] and all(row["stable"] for row in stable["rows"])
    assert _pairs(browser, scan="inverse_pairs", q="ZZZ")["total"] == 0


def test_sorting_reverses_and_keeps_the_scan_order_for_equal_values(scans):
    browser = webui.Browser(scans, port=8765)

    down = _pairs(browser, scan="inverse_pairs", sort="corr_prior", order="desc")["rows"]
    up = _pairs(browser, scan="inverse_pairs", sort="corr_prior", order="asc")["rows"]
    assert [row["corr_prior"] for row in down] == sorted((row["corr_prior"] for row in up), reverse=True)
    no_order = _pairs(browser, scan="inverse_pairs", sort="corr_prior")["rows"]  # a sort without an order goes up
    assert [row["corr_prior"] for row in no_order] == [row["corr_prior"] for row in up]
    tied = _pairs(browser, scan="inverse_pairs", sort="n")["rows"]  # every pair has the same overlap
    assert [row["ticker_b"] for row in tied] == [row["ticker_b"] for row in _pairs(browser, scan="inverse_pairs")["rows"]]


def test_delayed_pairs_filter_by_strength_lag_and_flags(scans):
    browser = webui.Browser(scans, port=8765)

    strong = _pairs(browser, scan="lagged_pairs", **{"min.strength": "0.5"})
    assert {(row["leader"], row["follower"], row["lag_days"]) for row in strong["rows"]} == {
        ("LEAD", "FOLL", 3), ("NEG", "FOLL", 3),  # the follower tracks LEAD, so it moves against NEG
    }
    at_three = _pairs(browser, scan="lagged_pairs", **{"eq.lag_days": "3"})
    assert all(row["lag_days"] == 3 for row in at_three["rows"]) and ("LEAD", "FOLL") in {
        (row["leader"], row["follower"]) for row in at_three["rows"]
    }
    for flag in ("stable", "significant_sidak"):
        rows = _pairs(browser, scan="lagged_pairs", **{f"flag.{flag}": "1"})["rows"]
        assert rows and all(row[flag] for row in rows)
    for row in strong["rows"]:
        assert set(row) >= {"same_day", "reverse", "prior", "sign_flip"}  # the terminal's day0/revrs/prior
        assert abs(row["same_day"]) < 0.15 and abs(row["prior"]) > 0.8


@pytest.mark.parametrize(
    "query, status, message",
    [
        ({"scan": "nope"}, 404, "unknown scan"),
        ({"scan": "../README"}, 404, "unknown scan"),
        ({}, 400, "scan is required"),
        ({"scan": "inverse_pairs", "sort": "nope"}, 400, "unknown column: sort=nope"),
        ({"scan": "inverse_pairs", "min.nope": "1"}, 400, "unknown column: min.nope"),
        ({"scan": "inverse_pairs", "min.corr": "abc"}, 400, "not a number"),
        ({"scan": "inverse_pairs", "max.corr": "nan"}, 400, "not a number"),
        ({"scan": "inverse_pairs", "max.corr": "inf"}, 400, "not a number"),
        ({"scan": "inverse_pairs", "flag.stable": "maybe"}, 400, "true or false"),
        ({"scan": "inverse_pairs", "limit": "5000"}, 400, "limit must be an integer between 1 and 1000"),
        ({"scan": "inverse_pairs", "limit": "2.5"}, 400, "limit must be an integer between 1 and 1000"),
        ({"scan": "inverse_pairs", "offset": "-1"}, 400, "offset must be an integer of at least 0"),
        ({"scan": "inverse_pairs", "eq.corr": "0.5"}, 400, "eq. needs a whole-number, true/false or text column"),
        ({"scan": "inverse_pairs", "min.ticker_a": "1"}, 400, "min.ticker_a needs a number column, and ticker_a is not one"),
        ({"scan": "inverse_pairs", "flag.corr": "1"}, 400, "flag.corr needs a true/false column, and corr is not one"),
        ({"scan": "inverse_pairs", "order": "sideways"}, 400, "order must be asc or desc"),
    ],
)
def test_bad_queries_are_refused_with_a_json_error(scans, query, status, message):
    response = webui.Browser(scans, port=8765).respond("GET", "/api/pairs", query, host=HOST)

    assert response.status == status
    assert message in json.loads(response.body)["error"]
    assert response.content_type.startswith("application/json")


def test_a_file_rewritten_by_a_new_scan_is_read_again(scans):
    browser = webui.Browser(scans, port=8765)

    assert _pairs(browser, scan="inverse_pairs")["total"] == 10
    three = {name: values for name, values in _market().items() if name in ("LEAD", "NEG", "T0")}
    _write_scan(scans, "inverse_pairs", "inverse", three, generated_at="2026-12-04T10:00:00-05:00")
    page = _pairs(browser, scan="inverse_pairs")

    assert page["total"] == 3


# --- the page, its files and what is refused ---------------------------------

def test_the_page_and_its_files_are_served_with_protective_headers(scans):
    browser = webui.Browser(scans, port=8765)

    page = browser.respond("GET", "/", {}, host=HOST)
    assert page.status == 200 and page.content_type == "text/html; charset=utf-8"
    assert page.headers["Content-Security-Policy"] == "default-src 'self'; frame-ancestors 'none'"
    assert page.headers["Cross-Origin-Resource-Policy"] == "same-origin"  # no other page embeds what this server answers
    assert page.headers["X-Content-Type-Options"] == "nosniff"
    assert page.headers["Cache-Control"] == "no-store"
    assert b'<script src="/app.js" defer>' in page.body and b'<link rel="stylesheet" href="/style.css">' in page.body
    script = browser.respond("GET", "/app.js", {}, host=HOST)
    assert script.status == 200 and script.content_type == "text/javascript; charset=utf-8"
    style = browser.respond("GET", "/style.css", {}, host=HOST)
    assert style.status == 200 and style.content_type == "text/css; charset=utf-8"
    icon = browser.respond("GET", "/favicon.svg", {}, host=HOST)  # without it the browser logs a 404
    assert icon.status == 200 and icon.content_type == "image/svg+xml"


def test_foreign_hosts_other_methods_and_unknown_paths_are_refused(scans):
    browser = webui.Browser(scans, port=8765)

    assert browser.respond("GET", "/api/scans", {}, host="evil.example:8765").status == 403
    assert browser.respond("GET", "/api/scans", {}, host=None).status == 403
    assert browser.respond("POST", "/api/scans", {}, host=HOST).status == 405
    assert browser.respond("GET", "/api/scans", {}, host="localhost:8765").status == 200
    for path in ("/data/sp500.csv", "/../README.md", "/README.md", "/static/../webui.py", "/api/unknown"):
        response = browser.respond("GET", path, {"scan": "inverse_pairs"}, host=HOST)
        assert response.status == 404, path


def test_the_http_handler_parses_a_real_request_without_sockets(scans):
    browser = webui.Browser(scans, port=8765)
    handler = webui._Handler.__new__(webui._Handler)
    handler.rfile = io.BytesIO(b"GET /api/pairs?scan=inverse_pairs&limit=2 HTTP/1.1\r\nHost: 127.0.0.1:8765\r\n\r\n")
    handler.wfile = io.BytesIO()
    handler.client_address = ("127.0.0.1", 50000)
    handler.server = SimpleNamespace(browser=browser)

    handler.handle_one_request()

    head, _, body = handler.wfile.getvalue().partition(b"\r\n\r\n")
    assert head.split(b"\r\n")[0] == b"HTTP/1.1 200 OK"
    assert b"Content-Type: application/json" in head and b"Cache-Control: no-store" in head
    assert len(json.loads(body)["rows"]) == 2


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
def test_the_http_handler_refuses_other_methods_with_the_api_answer(scans, method):
    """Left to `http.server`, these would get a 501 HTML page without the protective headers."""
    browser = webui.Browser(scans, port=8765)
    handler = webui._Handler.__new__(webui._Handler)
    request = f"{method} /api/scans HTTP/1.1\r\nHost: 127.0.0.1:8765\r\nContent-Length: 5\r\n\r\nhello"
    handler.rfile = io.BytesIO(request.encode("ascii"))
    handler.wfile = io.BytesIO()
    handler.client_address = ("127.0.0.1", 50000)
    handler.server = SimpleNamespace(browser=browser)

    handler.handle_one_request()

    head, _, body = handler.wfile.getvalue().partition(b"\r\n\r\n")
    assert head.split(b"\r\n")[0] == b"HTTP/1.1 405 Method Not Allowed"
    assert b"Content-Type: application/json" in head and b"frame-ancestors 'none'" in head
    assert json.loads(body) == {"error": "only GET requests are served"}
    assert handler.close_connection is True  # the unread body must not be taken for the next request


def test_the_handler_class_keeps_its_threads_to_a_timed_connection():
    assert webui._Handler.timeout is not None


def test_a_damaged_file_is_a_plain_500_and_the_console_says_what_happened(scans, capsys):
    # pandas reads a ragged row without a word; an unterminated quote is what it refuses
    (scans / "inverse_pairs.all.csv").write_bytes(b'ticker_a,ticker_b\n"LEAD,NEG\n')
    later = (scans / "inverse_pairs.all.csv").stat().st_mtime + 10  # the settings file lands last, as in a run
    os.utime(scans / "inverse_pairs.meta.json", (later, later))

    response = webui.Browser(scans, port=8765).respond("GET", "/api/pairs", {"scan": "inverse_pairs"}, host=HOST)

    assert response.status == 500
    assert json.loads(response.body) == {"error": "the server could not answer (RuntimeError); its console says why"}
    error = capsys.readouterr().err
    assert "error while answering GET /api/pairs:" in error
    # the file and the parser's reason are on the console of the person at the keyboard, not on the wire
    assert "could not read inverse_pairs.all.csv: ParserError" in error and "EOF inside string" in error


# --- starting the server -----------------------------------------------------

def test_a_taken_port_is_reported(monkeypatch, capsys, tmp_path):
    def refuse(*args, **kwargs):
        raise OSError(10048, "Only one usage of each socket address")

    monkeypatch.setattr(webui, "_Server", refuse)

    assert webui.serve(8765, tmp_path, open_browser=False) == 1
    assert capsys.readouterr().err.splitlines() == [
        "error: port 8765 is already in use; try --port with another number"
    ]


def test_serve_prints_the_address_opens_the_browser_and_stops_cleanly(monkeypatch, capsys, tmp_path):
    seen = {}

    class FakeServer:
        server_address = ("127.0.0.1", 8765)

        def __init__(self, address, handler, browser):
            seen["address"], seen["browser"] = address, browser

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            seen["closed"] = True

    monkeypatch.setattr(webui, "_Server", FakeServer)
    monkeypatch.setattr(webui.webbrowser, "open", lambda url: seen.setdefault("url", url))

    assert webui.serve(8765, tmp_path, open_browser=True) == 0

    assert "Browse the scans at http://127.0.0.1:8765/" in capsys.readouterr().out
    assert seen["address"] == ("127.0.0.1", 8765)
    assert seen["url"] == "http://127.0.0.1:8765/" and seen["closed"]
    assert seen["browser"].data_dir == tmp_path


def test_the_server_class_never_shares_a_port(monkeypatch):
    original = webui._Server

    class Offline(webui._Server):
        def __init__(self):  # no socket: only the class settings are read
            pass

    server = Offline()

    assert original.allow_reuse_address is False  # on Windows a reused address lets two copies share a port
    assert server.daemon_threads is True  # Ctrl+C is not held up by an open browser connection


def test_run_ui_passes_its_options(monkeypatch, tmp_path):
    seen = {}

    def fake_serve(port, data, open_browser):
        seen.update(port=port, data=data, opened=open_browser)
        return 0

    monkeypatch.setattr(webui, "serve", fake_serve)

    assert run_ui.main(["--port", "9000", "--data", str(tmp_path), "--no-browser"]) == 0
    assert seen == {"port": 9000, "data": str(tmp_path), "opened": False}
    assert run_ui.main(["--data", str(tmp_path)]) == 0
    assert seen["opened"] is True and seen["port"] == webui.DEFAULT_PORT


# --- the detail charts -------------------------------------------------------

def _chart(browser, **query):
    response = browser.respond("GET", "/api/chart", query, host=HOST)
    return response, json.loads(response.body)


def test_chart_series_rebases_the_prices_and_pairs_the_returns(scans):
    closes = pd.read_csv(scans / "lagged_pairs.closes.csv", index_col=0, parse_dates=True)
    response, chart = _chart(webui.Browser(scans, port=8765), scan="lagged_pairs", first="LEAD", second="FOLL", lag="3")

    assert response.status == 200
    assert chart["dates"] == [f"{day:%Y-%m-%d}" for day in closes.index]  # the dates both tickers have
    assert chart["prices"]["first"][0] == chart["prices"]["second"][0] == chart["prices"]["market"][0] == 100
    assert chart["prices"]["second"][-1] == pytest.approx(100 * closes["FOLL"].iloc[-1] / closes["FOLL"].iloc[0])
    assert len(chart["returns"]) == len(closes) - 1 - 3  # one point per follower date, once the lag allows
    leader_returns, follower_returns = closes["LEAD"].pct_change(), closes["FOLL"].pct_change()
    assert chart["returns"][0][:2] == [
        pytest.approx(leader_returns.iloc[1]), pytest.approx(follower_returns.iloc[4]),
    ]
    xs = [x for x, _, _ in chart["returns"]]
    ys = [y for _, y, _ in chart["returns"]]
    assert np.corrcoef(xs, ys)[0, 1] > 0.85  # the planted relationship is what the points show
    windows = [window for _, _, window in chart["returns"]]
    # both dates of a point have to be inside the window, as in the scan: 60 - 3 points, the pair's own n
    assert windows.count("ranking") == 57 and windows.count("prior") == 57
    assert windows[0] == "before" and windows[-1] == "ranking"
    pair = pd.read_csv(scans / "lagged_pairs.all.csv").query("leader == 'LEAD' and follower == 'FOLL'").iloc[0]
    assert pair["lag_days"] == 3 and pair["n"] == 57
    # the scan's windows, as its settings file records them (151 dates: 60, 60, 31)
    assert chart["windows"] == {
        "ranking_start": f"{closes.index[91]:%Y-%m-%d}", "prior_start": f"{closes.index[31]:%Y-%m-%d}",
    }
    assert chart["first"] == "LEAD" and chart["second"] == "FOLL" and chart["lag_days"] == 3


def test_chart_market_is_the_equal_weight_mean_return_of_the_scan(scans):
    closes = pd.read_csv(scans / "inverse_pairs.closes.csv", index_col=0, parse_dates=True)
    expected = 100 * (1 + closes.pct_change().mean(axis=1).fillna(0.0)).cumprod()

    _, chart = _chart(webui.Browser(scans, port=8765), scan="inverse_pairs", first="LEAD", second="NEG", lag="0")

    assert chart["prices"]["market"][-1] == pytest.approx(expected.iloc[-1])
    returns = closes.pct_change()
    assert chart["returns"][0][:2] == [pytest.approx(returns["LEAD"].iloc[1]), pytest.approx(returns["NEG"].iloc[1])]
    assert len(chart["returns"]) == len(closes) - 1  # no lag: the two returns of the same day


def test_chart_requests_for_missing_things_are_refused(scans):
    browser = webui.Browser(scans, port=8765)
    whole = "lag must be a whole number between 0 and 60"
    for query, status, message in [
        ({"scan": "lagged_pairs", "first": "NOPE", "second": "FOLL"}, 404, "unknown ticker: NOPE"),
        ({"scan": "lagged_pairs", "first": "LEAD", "second": "../FOLL"}, 404, "unknown ticker: ../FOLL"),
        ({"scan": "lagged_pairs", "first": "LEAD", "second": "FOLL", "lag": "x"}, 400, whole),
        ({"scan": "lagged_pairs", "first": "LEAD", "second": "FOLL", "lag": "200"}, 400, whole),
        ({"scan": "lagged_pairs", "first": "LEAD", "second": "FOLL", "lag": "-1"}, 400, whole),
        ({"scan": "lagged_pairs", "second": "FOLL"}, 400, "the two tickers of a pair are required"),
        ({"scan": "nope", "first": "LEAD", "second": "FOLL"}, 404, "unknown scan: nope"),
    ]:
        response, body = _chart(browser, **query)

        assert response.status == status, query
        assert message in body["error"], query


def test_the_chart_shows_the_scan_points_beside_a_missing_price(tmp_path):
    """The scan works on the whole calendar, where a missing close costs that
    day's return and the next one. The chart must not bridge the gap with a
    two-day return, and its ranking count is the pair's own `n`."""
    closes = make_closes(_market())
    gap = len(closes) - 20  # inside the ranking window
    closes.loc[closes.index[gap], "FOLL"] = np.nan
    bridged = closes["FOLL"].iloc[gap + 1] / closes["FOLL"].iloc[gap - 1] - 1  # what a chart that drops the gap would plot
    _write_scan_of(tmp_path, "lagged_pairs", "lagged", closes, "2026-12-03T22:00:00-05:00")
    _write_scan_of(tmp_path, "inverse_pairs", "inverse", closes, "2026-12-03T21:00:00-05:00")
    browser, returns = webui.Browser(tmp_path, port=8765), closes.pct_change()

    def plotted(first, second, lag):
        leader, follower = returns[first].shift(lag).to_numpy(), returns[second].to_numpy()
        shared = [position for position in range(len(returns)) if np.isfinite(leader[position]) and np.isfinite(follower[position])]
        return leader, follower, shared

    pair = pd.read_csv(tmp_path / "lagged_pairs.all.csv").query("leader == 'LEAD' and follower == 'FOLL'").iloc[0]
    _, chart = _chart(browser, scan="lagged_pairs", first="LEAD", second="FOLL", lag=str(pair["lag_days"]))
    leader, follower, shared = plotted("LEAD", "FOLL", int(pair["lag_days"]))
    assert len(chart["returns"]) == len(shared)
    for (x, y, _), position in zip(chart["returns"], shared):
        assert (x, y) == (pytest.approx(leader[position]), pytest.approx(follower[position]))
    assert all(abs(y - bridged) > 1e-9 for _, y, _ in chart["returns"])
    windows = [window for _, _, window in chart["returns"]]
    assert windows.count("ranking") == pair["n"] == 60 - pair["lag_days"] - 2  # the lag's rows, then the gap's two days

    pair = pd.read_csv(tmp_path / "inverse_pairs.all.csv").query("ticker_a == 'FOLL' and ticker_b == 'T0'").iloc[0]
    _, chart = _chart(browser, scan="inverse_pairs", first="FOLL", second="T0", lag="0")
    leader, follower, shared = plotted("FOLL", "T0", 0)
    assert len(chart["returns"]) == len(shared)
    for (x, y, _), position in zip(chart["returns"], shared):
        assert (x, y) == (pytest.approx(leader[position]), pytest.approx(follower[position]))
    assert [window for _, _, window in chart["returns"]].count("ranking") == pair["n"] == 58


def test_a_chart_needs_two_dates_that_both_tickers_have(tmp_path):
    closes = make_closes(_market())
    closes["LONE"] = np.nan
    closes.loc[closes.index[0], "LONE"] = 100.0  # one close, on one day
    closes["NEVER"] = np.nan  # a ticker the scan lists, never priced
    _write_scan_of(tmp_path, "inverse_pairs", "inverse", closes, "2026-12-03T21:00:00-05:00")
    browser = webui.Browser(tmp_path, port=8765)

    for second in ("LONE", "NEVER"):
        response, body = _chart(browser, scan="inverse_pairs", first="LEAD", second=second)
        assert response.status == 404, second
        assert body["error"] == f"LEAD and {second} share fewer than two dates"


def test_the_longest_chart_lag_is_what_the_scan_could_rank(tmp_path):
    # --max-lag may be as long as lookback - min_periods, 30 here, and not only the 5 this scan ranked
    closes = make_closes(_market())
    _write_scan_of(tmp_path, "lagged_pairs", "lagged", closes, "2026-12-03T22:00:00-05:00", max_lag=5, min_periods=30)
    browser = webui.Browser(tmp_path, port=8765)

    response, chart = _chart(browser, scan="lagged_pairs", first="LEAD", second="FOLL", lag="30")
    assert response.status == 200 and chart["lag_days"] == 30
    assert len(chart["returns"]) == len(closes) - 1 - 30  # every date once the leader's return exists
    response, body = _chart(browser, scan="lagged_pairs", first="LEAD", second="FOLL", lag="31")
    assert response.status == 400 and body["error"] == "lag must be a whole number between 0 and 30"


def test_a_pair_can_be_looked_up_exactly(scans):
    """What the page does for a selected pair that is not on the page shown:
    an exact match, not a search by ticker that a short ticker would flood."""
    query = {"eq.leader": "LEAD", "eq.follower": "FOLL", "limit": "1"}

    page = _pairs(webui.Browser(scans, port=8765), scan="lagged_pairs", **query)

    assert page["total"] == 1 and [(row["leader"], row["follower"]) for row in page["rows"]] == [("LEAD", "FOLL")]


def test_a_scan_without_saved_prices_says_so_and_still_lists_its_pairs(scans):
    (scans / "lagged_pairs.closes.csv").unlink()
    browser = webui.Browser(scans, port=8765)

    listing = json.loads(browser.respond("GET", "/api/scans", {}, host=HOST).body)
    assert listing[0]["name"] == "lagged_pairs" and listing[0]["has_closes"] is False
    response, body = _chart(browser, scan="lagged_pairs", first="LEAD", second="FOLL")
    assert response.status == 404
    assert body["error"] == "prices were not saved with this scan"
    assert _pairs(browser, scan="lagged_pairs")["total"] == 10
