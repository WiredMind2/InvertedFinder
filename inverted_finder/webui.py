"""Local web page over the files a scan leaves in its data folder.

One static page (``static/``) and a small JSON API, from the standard
library's `http.server`: no new dependency, no build step, nothing loaded
from elsewhere. The page is for one person at one keyboard. It listens on
127.0.0.1 only, answers GET requests sent to its own address only, and reads
nothing outside the data folder it was given, and in there only the files a
scan wrote (`report.write_full_results`). Every tested pair of a scan is read
once and kept in memory, so sorting and filtering never send the whole table
to the browser.
"""

import errno
import io
import json
import math
import sys
import threading
import traceback
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from . import config, lagged

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_PAGE = 1000
MAX_CHART_LAG = 60  # used only when a scan's settings do not say how long a delay it could rank
STATIC = Path(__file__).with_name("static")
STATIC_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
    "favicon.svg": "image/svg+xml",
}
SAFE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'",
    "Cross-Origin-Resource-Policy": "same-origin",
}
TICKER_COLUMNS = ("ticker_a", "ticker_b", "leader", "follower")


class Refused(Exception):
    """A request the page will not answer: an HTTP status and one line of
    explanation for the browser."""

    def __init__(self, status: int, error: str):
        super().__init__(error)
        self.status, self.error = status, error


@dataclass(frozen=True)
class Scan:
    name: str  # the output name the scan was written under, e.g. `lagged_pairs`
    meta_path: Path
    meta: dict
    all_path: Path
    closes_path: Path | None


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes
    content_type: str = "application/json; charset=utf-8"
    headers: dict = field(default_factory=dict)


def find_scans(data_dir) -> list[Scan]:
    """Every scan under `data_dir` whose files are complete, the most recent
    first. A settings file older than the files it names belongs to a run
    that is being replaced and is left out until it is done."""
    scans = []
    for meta_path in sorted(Path(data_dir).glob("*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            names = meta["files"]
            if meta["mode"] not in config.MODES or Path(names["all"]).name != names["all"]:
                continue
            all_path = meta_path.with_name(names["all"])
            written = [meta_path, all_path]
            if names.get("closes") and Path(names["closes"]).name == names["closes"]:
                closes_path = meta_path.with_name(names["closes"])
                if closes_path.is_file():
                    written.append(closes_path)
                else:
                    closes_path = None  # a scan from before prices were saved
            else:
                closes_path = None
            if not all_path.is_file():
                continue
            if meta_path.stat().st_mtime < max(path.stat().st_mtime for path in written):
                continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # unreadable, or a file that vanished while it was being looked at
        scans.append(Scan(meta_path.name[: -len(".meta.json")], meta_path, meta, all_path, closes_path))
    return sorted(scans, key=lambda scan: str(scan.meta.get("generated_at", "")), reverse=True)


def query_pairs(frame: pd.DataFrame, query: dict[str, str]) -> tuple[int, int, int, list[dict]]:
    """The rows a table request selects, out of every tested pair of a scan.

    `q` keeps the pairs with a ticker that contains the text; `min.COL` and
    `max.COL` filter a number column, `eq.COL` a whole-number, true/false or
    text column and `flag.COL` a true/false column (true for `1`, false for
    `0`); `sort` and `order` sort it, ascending unless `order` says
    otherwise, with equal values keeping the scan's order; `offset` and
    `limit` take one page. A row whose cell is missing never passes a `min.`
    or `max.` filter."""
    kept = frame
    text = (query.get("q") or "").strip().upper()
    tickers = [column for column in TICKER_COLUMNS if column in frame.columns]
    if text:
        hits = kept[tickers].apply(lambda column: column.str.upper().str.contains(text, regex=False))
        kept = kept[hits.any(axis=1)]
    for key, value in query.items():
        kind, _, column = key.partition(".")
        if kind not in ("min", "max", "eq", "flag") or not column:
            continue
        if column not in frame.columns:
            raise Refused(400, f"unknown column: {key}")
        series = kept[column]
        if kind == "flag":
            if not _true_or_false(series):
                raise Refused(400, f"{key} needs a true/false column, and {column} is not one")
            kept = kept[series == _boolean(value, key)]
        elif kind == "eq":
            if series.dtype == bool:
                wanted = _boolean(value, key)
            elif series.dtype.kind in "iu":
                wanted = _whole(value, key, f"{key} needs a whole number")
            elif series.dtype.kind in "OU":
                wanted = value
            else:
                raise Refused(400, f"eq. needs a whole-number, true/false or text column: {key}")
            kept = kept[series == wanted]
        else:
            if series.dtype.kind not in "fiu":
                raise Refused(400, f"{key} needs a number column, and {column} is not one")
            bound = _number(value, key)
            kept = kept[series >= bound] if kind == "min" else kept[series <= bound]
    total = len(kept)
    offset = _whole(query.get("offset", "0"), "offset", "offset must be an integer of at least 0")
    below = f"limit must be an integer between 1 and {MAX_PAGE}"
    limit = _whole(query.get("limit", "100"), "limit", below)
    if offset < 0:
        raise Refused(400, "offset must be an integer of at least 0")
    if not 1 <= limit <= MAX_PAGE:
        raise Refused(400, below)
    sort = query.get("sort", "")
    order = query.get("order", "asc")
    if order not in ("asc", "desc"):
        raise Refused(400, "order must be asc or desc")
    if sort:
        if sort not in frame.columns:
            raise Refused(400, f"unknown column: sort={sort}")
        kept = kept.sort_values(sort, ascending=order == "asc", kind="mergesort", na_position="last")
    return total, offset, limit, _records(kept.iloc[offset : offset + limit])


def _true_or_false(series: pd.Series) -> bool:
    """A true/false column: read as booleans, or text cells that are all
    true or false once the missing ones are left out."""
    if series.dtype == bool:
        return True
    return series.dtype.kind in "OU" and series.dropna().map(lambda value: isinstance(value, (bool, np.bool_))).all()


def _number(value: str, key: str) -> float:
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise Refused(400, f"{key} is not a number: {value!r}")
    return number


def _whole(value: str, key: str, message: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise Refused(400, message) from None


def _boolean(value: str, key: str) -> bool:
    if value.lower() in ("1", "true", "yes", "on"):
        return True
    if value.lower() in ("0", "false", "no", "off"):
        return False
    raise Refused(400, f"{key} must be true or false, got {value!r}")


def _largest_lag(settings) -> int:
    """The longest delay a scan could rank: `--max-lag` may be as long as
    the ranking window leaves room for. `MAX_CHART_LAG` when the settings
    do not say."""
    try:
        return max(int(settings["max_lag"]), int(settings["lookback"]) - int(settings["min_periods"]))
    except (KeyError, TypeError, ValueError):
        return MAX_CHART_LAG


def _records(page: pd.DataFrame) -> list[dict]:
    """Rows as plain JSON values: a missing cell becomes null."""
    rows = page.astype(object).where(page.notna(), None).to_dict(orient="records")
    return [{key: value.item() if hasattr(value, "item") else value for key, value in row.items()} for row in rows]


def _signed_strength(frame: pd.DataFrame, pearson: str, rank: str) -> np.ndarray:
    """The terminal's signed robust strength; no sign when there is none."""
    signed = np.sign(frame[pearson]) * lagged.strength_of(frame[pearson], frame[rank])
    return np.where(signed == 0, 0.0, signed)


def chart_series(
    closes: pd.DataFrame, first: str, second: str, lag: int, ranking_start, prior_start=None
) -> dict:
    """What the detail view draws for one pair, out of the closes the scan
    used. The prices are taken on the dates both tickers share and rebased to
    100, with the scan's equal-weight market on the same dates. `returns`
    holds the points the scan's correlation was computed from, on the whole
    calendar as the scan does it: `x` is the return of `first` from `lag`
    rows earlier, `y` the return of `second` on that later date, and a point
    is kept only when both exist. Each is labelled by where both of its dates
    fall: `ranking` when the earlier one is in the ranking window, `prior`
    when both are in the window before, otherwise `before`."""
    for ticker in (first, second):
        if ticker not in closes.columns:
            raise Refused(404, f"unknown ticker: {ticker}")
    both = closes[[first, second]].dropna()
    if len(both) < 2:
        raise Refused(404, f"{first} and {second} share fewer than two dates")
    returns = closes[[first, second]].pct_change()
    leader, follower = returns[first].shift(lag).to_numpy(), returns[second].to_numpy()
    shared = [position for position in range(lag, len(returns)) if np.isfinite(leader[position]) and np.isfinite(follower[position])]
    market = _market_index(closes).reindex(both.index)
    days = closes.index
    return {
        "first": first,
        "second": second,
        "lag_days": lag,
        "dates": [f"{day:%Y-%m-%d}" for day in both.index],
        "prices": {
            "first": _rebased(both[first]),
            "second": _rebased(both[second]),
            "market": _rebased(market),
        },
        "returns": [
            [
                float(leader[position]),
                float(follower[position]),
                _window_of(days[position - lag], days[position], ranking_start, prior_start),
            ]
            for position in shared
        ],
        "windows": {
            "ranking_start": f"{ranking_start:%Y-%m-%d}",
            "prior_start": f"{prior_start:%Y-%m-%d}" if prior_start is not None else None,
        },
    }


def _market_index(closes: pd.DataFrame) -> pd.Series:
    """The scan's tickers as one equal-weight index: each day's mean return
    over the tickers that have one, cumulated from 100."""
    mean_return = closes.pct_change().mean(axis=1).fillna(0.0)
    return 100.0 * (1.0 + mean_return).cumprod()


def _rebased(series: pd.Series) -> list[float]:
    values = series.to_numpy(dtype=float)
    return (100.0 * values / values[0]).tolist()


def _window_of(leader_day, follower_day, ranking_start, prior_start) -> str:
    """The window a point belongs to. The scan ranks a window's returns
    against the same window's shifted by the lag, so both dates of a point
    have to be inside it: that leaves `lookback - lag` points, the pair's
    `n`, not `lookback`."""
    if leader_day >= ranking_start:
        return "ranking"
    if prior_start is not None and leader_day >= prior_start and follower_day < ranking_start:
        return "prior"
    return "before"


class Browser:
    """Answers the page's requests from the scans in one data folder."""

    def __init__(self, data_dir=config.DATA_DIR, port: int | None = None):
        self.data_dir = Path(data_dir)
        self.port = port
        self._lock = threading.Lock()
        self._reading: dict[str, threading.Lock] = {}
        self._frames: dict[tuple, pd.DataFrame] = {}
        self._closes_cache: dict[tuple, pd.DataFrame] = {}

    def scans(self) -> list[Scan]:
        return find_scans(self.data_dir)

    def respond(self, method: str, path: str, query: dict[str, str], host: str | None) -> Response:
        try:
            if method != "GET":
                raise Refused(405, "only GET requests are served")
            if self.port is None or host not in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
                raise Refused(403, "this page is served on 127.0.0.1 only")
            return self._route(path, {key: value for key, value in query.items() if value != ""})
        except Refused as refusal:
            return self._json({"error": refusal.error}, refusal.status)
        except Exception as error:  # a damaged file must not take the server down
            print(f"error while answering {method} {path}:", file=sys.stderr)
            traceback.print_exc()
            return self._json({"error": f"the server could not answer ({type(error).__name__}); its console says why"}, 500)

    def _route(self, path: str, query: dict[str, str]) -> Response:
        if path == "/" or path[1:] in STATIC_TYPES:
            name = "index.html" if path == "/" else path[1:]
            return Response(200, (STATIC / name).read_bytes(), STATIC_TYPES[name], dict(SAFE_HEADERS))
        if path == "/api/scans":
            return self._json([
                {
                    "name": scan.name,
                    "mode": scan.meta["mode"],
                    "generated_at": scan.meta.get("generated_at"),
                    "pairs": len(self._frame(scan)),
                    "has_closes": scan.closes_path is not None,
                    "meta": scan.meta,
                }
                for scan in self.scans()
            ])
        if path == "/api/pairs":
            return self._pairs(query)
        if path == "/api/chart":
            return self._chart(query)
        raise Refused(404, f"nothing is served at {path}")

    def _scan(self, query: dict[str, str]) -> Scan:
        name = query.get("scan")
        if not name:
            raise Refused(400, "scan is required")
        scan = next((scan for scan in self.scans() if scan.name == name), None)
        if scan is None:
            if Path(name).name == name and (self.data_dir / f"{name}.meta.json").is_file():
                raise Refused(404, f"the scan {name} is being replaced by a new run; reload in a moment")
            raise Refused(404, f"unknown scan: {name}")
        return scan

    def _pairs(self, query: dict[str, str]) -> Response:
        scan = self._scan(query)
        total, offset, limit, rows = query_pairs(self._frame(scan), query)
        return self._json({"scan": scan.name, "total": total, "offset": offset, "limit": limit, "rows": rows})

    def _chart(self, query: dict[str, str]) -> Response:
        scan = self._scan(query)
        if scan.closes_path is None:
            raise Refused(404, "prices were not saved with this scan")
        first, second = query.get("first", ""), query.get("second", "")
        if not first or not second:
            raise Refused(400, "the two tickers of a pair are required")
        largest = _largest_lag(scan.meta.get("settings"))
        rule = f"lag must be a whole number between 0 and {largest}"
        lag = _whole(query.get("lag", "0"), "lag", rule)
        if not 0 <= lag <= largest:
            raise Refused(400, rule)
        windows = scan.meta.get("windows") or {}
        try:
            ranking_start = pd.Timestamp(windows["ranking"]["start"])
        except (KeyError, TypeError, ValueError):
            raise Refused(404, "the scan's settings do not say which window it ranked") from None
        prior = windows.get("prior") or {}
        prior_start = pd.Timestamp(prior["start"]) if prior.get("start") else None
        chart = chart_series(
            self._closes(scan), first, second, lag, ranking_start, prior_start
        )
        return self._json(chart)

    def _closes(self, scan: Scan) -> pd.DataFrame:
        """The closes a scan used."""
        return self._read(self._closes_cache, scan.closes_path, lambda data: pd.read_csv(data, index_col=0, parse_dates=True))

    def _frame(self, scan: Scan) -> pd.DataFrame:
        """Every tested pair of `scan`, with the terminal's signed strengths."""

        def parse(data):
            frame = pd.read_csv(data)
            if {"corr_same_day", "corr_same_day_rank", "corr_reverse", "corr_lag_prior_rank"} <= set(frame.columns):
                frame = frame.assign(
                    same_day=_signed_strength(frame, "corr_same_day", "corr_same_day_rank"),
                    reverse=_signed_strength(frame, "corr_reverse", "corr_reverse_rank"),
                    prior=_signed_strength(frame, "corr_lag_prior", "corr_lag_prior_rank"),
                )
            return frame

        return self._read(self._frames, scan.all_path, parse)

    def _read(self, cache: dict, path: Path, parse) -> pd.DataFrame:
        """A file parsed once per version of it (name, modification time and
        size). Its bytes are read at once, so the file is held open only for
        a moment: on Windows a scan cannot swap its new version in while the
        page is reading the old one. Each file is read under its own lock,
        so a table being loaded does not hold up a chart."""
        with self._lock:
            guard = self._reading.setdefault(str(path), threading.Lock())
        with guard:
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size)
            with self._lock:
                if key in cache:
                    return cache[key]
            try:
                parsed = parse(io.BytesIO(path.read_bytes()))
            except Exception as error:  # say which file, since the parser only sees memory
                raise RuntimeError(f"could not read {path.name}: {type(error).__name__}") from error
            with self._lock:
                for stale in [old for old in cache if old[0] == key[0] and old != key]:
                    del cache[stale]
                cache[key] = parsed
                return parsed

    def _json(self, payload, status: int = 200) -> Response:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        return Response(status, body, headers=dict(SAFE_HEADERS))


class _Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows a reused address lets a second copy share the port silently
    daemon_threads = True

    def __init__(self, address, handler, browser: Browser):
        super().__init__(address, handler)
        self.browser = browser


class _Handler(BaseHTTPRequestHandler):
    """GET requests in, `Browser` responses out; every other method gets the
    API's refusal. Nothing else: no request log, and no path of the data
    folder is ever mapped to a file."""

    protocol_version = "HTTP/1.1"  # one connection carries the page, its files and the API calls
    timeout = 30  # an idle connection does not hold a thread for good

    def do_GET(self):
        parsed = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(parsed.query, keep_blank_values=True).items()}
        self._send(self.server.browser.respond("GET", parsed.path, query, self.headers.get("Host")))

    def _refuse(self):
        """Left alone, `http.server` answers these with a 501 of its own, an
        HTML page without the protective headers."""
        response = self.server.browser.respond(self.command, urlsplit(self.path).path, {}, self.headers.get("Host"))
        self.close_connection = True  # whatever body the request carries is left unread
        self._send(response, body=self.command != "HEAD")

    do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_TRACE = _refuse

    def _send(self, response: Response, body: bool = True):
        try:
            self.send_response(response.status)
            for name, value in {**response.headers, "Content-Type": response.content_type}.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(response.body)))
            self.end_headers()
            if body:
                self.wfile.write(response.body)
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # the browser went away mid-answer: nothing is left to do

    def log_message(self, format, *args):
        pass  # one person's browsing is not worth a log line


def serve(port: int = DEFAULT_PORT, data_dir=config.DATA_DIR, open_browser: bool = True) -> int:
    """Show the page in the browser and serve it until Ctrl+C."""
    browser = Browser(data_dir, port=port)
    try:
        server = _Server((HOST, port), _Handler, browser)
    except OSError as error:
        taken = getattr(error, "errno", None) in (errno.EADDRINUSE, 10048) or getattr(error, "winerror", None) == 10048
        if taken:
            print(f"error: port {port} is already in use; try --port with another number", file=sys.stderr)
        else:
            print(f"error: cannot listen on {HOST}:{port} ({error})", file=sys.stderr)
        return 1
    browser.port = server.server_address[1]
    address = f"http://{HOST}:{browser.port}/"
    print(f"Browse the scans at {address} (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
