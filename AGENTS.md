# InvertedFinder

Ranks pairs of stocks whose daily returns are linked, in two modes. `inverse`
("inverse pairs"): pairs that move in opposite directions. `lagged` ("delayed
pairs"): a leader whose returns are tracked by a follower one to five days
later. Both load a universe (S&P 500 by default, or any ticker list), download
recent daily adjusted closes from Yahoo Finance, rank with reliability
statistics over a lookback window, and print the table / write a CSV.
`python run_ui.py` browses the saved scans in a local web page, and
`python run_backtest.py` backtests monthly strategies built from them along
`docs/backtest-protocol.md`. Python CLI, no API key.

## Work register

- Stories live in `docs/work/items/US-XXX.md`. Edit them directly; update
  `Status` as work moves.
- Before minting a new ID, scan `docs/work/items/` and `docs/work/archive/`;
  IDs are stable (`US-012`) and never reused.
- `docs/work/README.md` is the index (items, epics, icebox, archive).
- A story is Done only per `docs/work/definition-of-done.md`.
- Never delete `docs/agile/` or `docs/work/archive/`.

## Conventions

- Data lives in `data/` (gitignored): `sp500.csv` (constituent cache) and, per
  output name (`inverse_pairs`, `lagged_pairs`, or any `--out` stem), four
  files that a scan replaces whole at each run: `<name>.csv` (top rows),
  `<name>.all.csv` (every tested pair with a `qualifying` flag),
  `<name>.closes.csv` (the closes it used) and `<name>.meta.json` (settings,
  windows, counts; written last). Only the latest scan per name is kept.
- Pure logic (analytics, lagged, report, universe parsing) is network-free and
  unit-tested; network code (`provider.fetch_closes`, the Wikipedia fetch in
  `universe.py`) is a thin wrapper. Tests never touch the network.
- The web page (`run_ui.py`, `inverted_finder/webui.py` and `static/`) uses
  only the standard library's `http.server` and plain HTML/CSS/JS: no
  framework, nothing from a CDN. It listens on 127.0.0.1, answers GET
  requests sent to its own address only, and reads nothing but the scan
  files. Its logic is tested through `Browser.respond` without sockets;
  the HTTP handler is driven with `BytesIO` streams because
  `socket.socketpair` calls `connect` on Windows. Browser checks write
  screenshots under `.playwright-mcp/` (gitignored).
- The page script (`static/app.js`) has no test runner: after a change run
  `node --check` on it and look at the page in a browser. A navigation to
  the same address is only a hash change and keeps the old script, so force
  a reload (`location.reload()`) and read the DOM (tick texts, point counts)
  rather than judging from a screenshot. The detail charts come from
  `/api/chart` (`webui.chart_series`): returns on the whole calendar as the
  scan computes them (a missing price costs its day and the next), a point
  kept only where both returns exist and labelled by both of its dates, so
  the points labelled `ranking` number the pair's `n`. Page state is written
  with `history.replaceState`, so Back leaves the page instead of undoing
  single filter changes.
- A claim about what the page shows is checked through the page's own
  request (the query the script builds, or the control clicked in a
  browser), never through a hand-written API call: the script can add
  parameters the call leaves out (2026-12-04, "untick lists every pair" was
  confirmed against the API while the page quietly sent a minimum strength).
- The server reads each scan file under its own lock, from bytes read at
  once, because on Windows a scan cannot swap its new file in while the page
  holds the old one open (measured: a direct `read_csv` on the 38 MB table
  refused every swap during its 0.13 s). Every method other than GET goes
  through the handler (`do_POST` and friends) so it gets the API's 405 with
  the protective headers; `http.server`'s own answer is a 501 HTML page
  without them.
- The backtests (`run_backtest.py`, `inverted_finder/history.py`,
  `formation.py`, `backtest.py`) follow `docs/backtest-protocol.md`: the
  protocol and its verdict were committed before the first strategy return
  was computed and are not edited after seeing results; a later idea is an
  exploratory variant beside the headline. Every run reads one frozen
  history (`data/backtest_history_<date>.csv.gz` with its manifest, sha256
  checked). The monthly ranking is the scan's own (`lagged.strength_of`,
  `passes` and `_best` on fast matrices, tested equal to
  `lagged.rank_lagged_pairs`). Per-ticker attributes (joining dates,
  sectors) are attached to price columns by ticker: the constituent file and
  Yahoo order tickers differently, and a positional mask once scrambled a
  whole table (2026-12-04). Lagged returns are paired positionally: pandas'
  `.corr()` aligns two sliced series on their dates and measures the same
  day. Yahoo's history carries another security's frozen prices under a
  reused ticker before a company joins (`SW`, `FERG`, `AMCR`), which is why
  a stock counts only once its whole formation window lies after it joined.
  The engine (`backtest.py`) works in pair units: a pair fully on is long
  one unit and short one, a book of N pairs has N units a side as its
  capital, so a stock's weight is 1/N. A strategy hands it a `Plan` of
  events and intervals on points (a session's open or close); the engine
  derives from it what each session earns overnight and inside the day, the
  hedge units, the borrow and the cost of each change in a stock's net
  position, carried by ticker from book to book. A cost is booked on the
  session it is paid in. A stock that stops trading inside its month is
  held at its last price (Sandisk after 2026-11-19). The readings the
  protocol left open are fixed in its last section.
- Each rule of `formation.py` and `backtest.py` has a test that fails when
  the rule is broken: `python tests/mutations/formation_mutations.py` and
  `python tests/mutations/backtest_mutations.py` rewrite one line of the
  module at a time and exit 1 if no test notices a break. After changing
  either module run the one for it; a new rule needs its line in that list.
  The same goes for `strategies.py` and `backtest_report.py`.
- A strategy (`inverted_finder/strategies.py`) returns, for one book, one
  row a decision in pair units: row t is what the book holds after the
  signal at the close of d_t, and `backtest.one_day` turns the rows into a
  plan. `runner.library(source)` forms the books once;
  `runner.run(library, strategy, ...)` runs one setting over them under
  the three hedges at once. A new strategy needs a hand-built case for the
  day its signal answers, a planted link that pays and stops paying when
  the signal is a day late, a market without links that earns nothing, and
  its lines in `tests/mutations/strategies_mutations.py`. The report's
  reference rows (SPY, the equal-weight universe, cash) are measured over
  the run's own sessions, not over the whole history: the first report
  showed SPY from 2007 in a table headed 2010 (2026-12-04).
- The inverse strategy's three direction rules are one function
  (`strategies.inverse(..., rule=...)`) run by `runner.rules(library, ...)`;
  only `HEADLINE_RULE` gets the protocol's verdict and the report says so
  under each rule. The rules stack in the same three files behind a `rule`
  column; a pair's own column is `direction`, never `rule`. "The N most
  negatively correlated pairs" has no floor on the correlation: in 2010 a
  typical book offered 8.5 negative pairs, so 15% of the pairs selected over
  2010-2026 were positive, and the report prints that share by year. A result
  never changes the headline: "negative pairs only" is an exploratory variant.
- The pairs rule (`strategies.pairs_rule`, run by `strategies.pairs_books`
  over consecutive books) is a state machine, not a row a decision. Every
  close is read once: a book reads from its formation close to the close
  before its last session and hands on what it holds (`Held.carried`), and
  the next book reads that close as its own. A holding is one interval a
  pair in its plan (`pairs_plan`), never one a session: the engine pays a
  day a position slept into on what the night made it worth, and only sees
  that inside one interval. Its readings are in the protocol's last section,
  fixed before its first return (2026-12-05). `strategies.ENTRY` holds each
  strategy's own threshold (2 for the pairs rule); `--threshold` on the
  command line overrides it for every strategy asked. A carried pair goes on
  only as the same pair (`going` in `pairs_plan`), never through a stock that
  turns up in a new pair held the same way: the selected pairs are clusters
  of sector peers whose pairing reshuffles, and the fix changed the plans of
  100 of the 203 books (2026-12-05).
- The verdict (`inverted_finder/baselines.py`, `assessment.py`):
  `baselines.run_draws` forms the books one at a time and runs every draw of a
  band through the engine a headline book uses; a draw is seeded with
  `[SEED, draw, month]`. A band is judged on the lower Sharpe of the two
  hedges at its 0.983 quantile (`nanquantile`: a book without a Sharpe is no
  draw, and the verdict row says how many). `assessment.judge` refuses a book
  that is not at its headline setting (`runner.headline`), and the command
  line refuses `--baselines` together with `--top`, `--threshold`,
  `--execution`, `--cost-bps`, `--rule`, `--start` or `--end`: the verdict is
  for the protocol's books over their whole period. A stock without a sector
  is a sector of its own in the sector-matched band. The grid (`runner.grid`) holds no
  verdict: the protocol's is for the headline only. A random book of the
  inverse strategy draws from the whole table, mostly pairs that move
  together, so its band is not like for like: the verdict table prints each
  band's median turnover beside the headline's.
- `python run_backtest.py --strategy all --baselines 2000` takes an hour and
  a half on 14 processes (83 and 92 minutes measured). Start it apart from
  the session (own process group, leaving the session's job: a background
  task of the session died with it at the bands, 2026-12-05), with
  `python -u`, a log of its own and an end-of-run line to wait on, and edit
  nothing under `inverted_finder/` while it runs: every band spawns fresh
  processes that import from disk. It writes `data/backtest_grid.csv`,
  `backtest_baselines.csv` and `backtest_verdict.csv` beside each strategy's
  three files. The verdict of 2026-12-05 is in the README's "Backtests"
  section and in `docs/work/items/US-017.md`: no evidence that any of the
  three strategies adds value.
- Three slips a review caught that the tests could not (2026-12-05), each
  with its trap: a hand-computed expected value that restates the code's own
  expression tests nothing (the Sharpe's standard error was the one-period
  formula applied to an annualised Sharpe), two reference frames were built
  differently (SPY's above cash, the equal-weight universe's not), and state
  kept under a key was compared by its parts (a carried pair recognised stock
  by stock). Derive a test's value by another route than the code, build
  every reference frame the same way, and compare keyed state by key.
- The mutation harness (`tests/mutations/_runner.py`) runs only the tests
  that take no argument and no fixture, so a rule's test must take neither to
  count (the baselines' equality with `runner.run` is a loop inside one test
  for that reason). A test that waited for an error counts as failed when
  none comes. The harnesses cover `formation.py`, `backtest.py`,
  `strategies.py`, `backtest_report.py` and, in `assessment_mutations.py`,
  `assessment.py`, `baselines.py`, the grid and the verdict table.
- A figure quoted in a story comes from the report, its CSV files, or a probe
  cross-checked against one of them: a probe that counted position legs as
  pairs reported a position on 72% of the pair-sessions where the months
  file's cost implies 36% (2026-12-05).
- A quoted figure is checked by deriving it from the files, never by looking
  a typed string up in the text, and a "none" is a sum over the file: a
  checker that searched the stories for hand-typed figures passed while the
  text said no selected pair was left without a sector match "for the
  others", and the pairs rule's band held 26 over its 2,000 draws under a
  progress line that printed 0.0 (2026-12-05). A paragraph that records a
  result measured before a fix is measured again after it or says which of
  its figures moved: the pairs rule's 2020 read +8.8% before the fix of its
  plan and +8.2% after.
- A figure is quoted under the convention the text has fixed, and every
  term of a seed and every comparison has its own break in the harness: the
  README quoted the pairs rule's zero-cost cell unhedged (Sharpe 0.52 [0.05,
  1.00]) beneath a table on the weaker hedge, where that cell reads 0.45
  [-0.03, 0.93]; a seed `[SEED, draw, month]` had a break for the month and
  none for the draw; `== way` had none for the comparison (2026-12-05, found
  by a second review, not by the checker above). And a figure read from one
  row is not read from the file: "the hedge costs 1.3 bp a year in a
  zero-cost cell" held for the pairs rule's rows and not for the one-day
  strategies', at 27 to 163.
- Yahoo: daily bars via yfinance with `auto_adjust=True`, so `Close` is
  split/dividend-adjusted. yfinance logs per-symbol failures instead of
  raising them: a symbol Yahoo does not know comes back as an all-NaN or
  absent column and is reported as missing, not retried. A rate limit is
  detected from the reasons yfinance logs and only then retried. The day's
  data moves in the evening (2026-12-03: the whole market's last close was
  missing at 21:00 and back at 23:16), so rows where no ticker has a close
  are dropped and business days without prices draw a warning. Unofficial
  endpoint: it can change without notice.
- The Wikipedia S&P 500 list needs a descriptive `User-Agent`; a damaged
  cache or a failed download falls back to the dated snapshot
  `universe/sp500.txt`.
- Settings and thresholds are validated before anything is downloaded; the
  delayed-only options (`--max-lag`, `--min-edge`) are a usage error in the
  inverse mode.
- Delayed mode ranks by robust strength (the weaker of Pearson and Spearman,
  0 on a sign clash), takes significance from the rank correlation (exact
  Spearman: series are grouped by where they have values and every group of
  leaders is ranked against every group of followers; a ranking per pair went
  quadratic when the whole market missed a day), and applies the edge filter
  to robust strengths on both sides. `stable` (same sign in the prior window)
  is a coin flip by chance: the prior magnitude and the chance check are the
  evidence.
- The chance check counts a pair only when the two tickers' rotations stay
  more than `max_lag` apart, because otherwise the pair keeps a shifted copy
  of its same-day link (713 of 957 "chance" hits were that artifact), and it
  is skipped below 10 tickers, where the copy's market part reuses the pair's
  own returns.
- Tests stay offline by construction: `tests/conftest.py` blocks Python
  sockets and replaces `yfinance.download` and `requests.get` with raising
  stubs. A test that needs one patches its own fake.
- Results are statistics, not advice. With ~125k pairs the most extreme sample
  correlations are mostly noise: read `significant_sidak` and `stable` before
  acting. In delayed mode no same-market pair came close to significance
  (S&P 500, 2026-12-03: 471 qualifying pairs against about 267 without any
  timing link, 0 significant; the excess is mostly next-day reversal
  patterns).
