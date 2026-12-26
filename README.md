# InvertedFinder

Finds pairs of stocks whose daily returns are linked. In **inverse** mode it
ranks pairs that move in opposite directions. In **delayed** mode it ranks
"leader and follower" pairs: one ticker's returns track the other's from one
to five days earlier, positively or negatively. It loads a universe (the S&P
500 by default, or any ticker list), downloads recent daily adjusted closes
from Yahoo Finance, and reports the strongest pairs with reliability
statistics in the terminal and in a CSV.

Nothing here is investment advice.

## How it works

1. **Universe**: the S&P 500 constituents from Wikipedia (cached, with a dated
   offline snapshot), or your own `--tickers` list or ticker file.
2. **Prices**: daily closes from Yahoo Finance through yfinance,
   split- and dividend-adjusted, covering two lookback windows.
3. **Ranking** over the last `--lookback` days (default 126):
   - *Inverse mode*: for every unordered pair, the correlation of daily
     returns, most negative first.
   - *Delayed mode*: for every pair, both directions and every lag from 1 to
     `--max-lag` days. The pair's leader, follower and lag are the combination
     with the highest robust strength: the weaker of the Pearson and the rank
     (Spearman) correlation, so a few extreme days cannot pass for a
     relationship.
4. **Reliability**: an out-of-sample check in the equally long window before
   (`stable`, `prior`), a p-value and a Sidak-corrected significance flag,
   because with 125,000 pairs (1.25 million delayed correlations) the
   strongest-looking pairs are partly sampling noise. Delayed mode also counts
   how many pairs a re-timed copy of the same returns produces. Pairs whose
   histories overlap too little are counted as skipped, not silently dropped.
5. **Output**: an ASCII table in the terminal and a CSV with full precision.

## Setup

Python 3.12 (tested with 3.12.10, yfinance 1.8.0, pandas 3.1.2). No API key.

Windows:

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_scan.py
```

macOS / Linux:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_scan.py
```

## Usage

```
python run_scan.py                                        # S&P 500, inverse pairs, last 126 daily returns
python run_scan.py --tickers SPY,SH,AAPL,MSFT             # your own list
python run_scan.py --universe my_tickers.txt              # one per line, or the first CSV column
python run_scan.py --lookback 60 --top 50 --stable-only   # shorter window, more rows, persistent pairs only
python run_scan.py --min-abs-corr 0.3 --out results/pairs.csv
python run_scan.py --mode lagged                          # delayed pairs, lags 1 to 5
python run_scan.py --mode lagged --max-lag 10 --min-prior 0.2
python run_scan.py --mode lagged --tickers <ticker>,<ticker-that-may-follow-it>
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--mode` | `inverse` | `inverse`: pairs moving in opposite directions; `lagged`: one ticker follows another |
| `--universe` | `sp500` | `sp500`, or the path of a ticker file |
| `--tickers` | | comma-separated tickers; skips the S&P 500 list |
| `--refresh-universe` | off | fetch the S&P 500 list again even if cached |
| `--max-lag` | 5 | delayed mode only: largest delay tried, in trading days (a usage error in inverse mode) |
| `--lookback` | 126 | daily returns in the ranking window |
| `--recent` | 5 | closes spanned by the recent-return columns |
| `--top` | 25 | pairs to print and write |
| `--min-periods` | 60 | returns a ticker needs in the window to be ranked |
| `--min-abs-corr` | 0.0 (inverse), 0.3 (delayed) | inverse: keep pairs with `corr <= -VALUE`; delayed: keep pairs whose robust strength is at least VALUE |
| `--min-edge` | 0.0 | delayed mode: the lagged strength must exceed the same-day strength, and the reverse direction's strength at the same lag, by this much |
| `--min-prior` | 0.0 | keep only pairs whose correlation (inverse mode) or robust strength (delayed mode) in the window before has the same sign and at least this magnitude |
| `--stable-only` | off | keep only pairs whose correlation in the window before has the same sign (inverse mode: negative) |
| `--out` | `data/inverse_pairs.csv`, or `data/lagged_pairs.csv` in delayed mode | CSV output path (parents are created) |

A ticker file has one ticker per line, or the first column of a CSV; `#`
starts a comment and a `Ticker`/`Symbol` header row is ignored. Tickers use
Yahoo's own format (`BRK-B`, `VOD.L`).

### Columns: inverse mode

| Column | Meaning |
|--------|---------|
| `rank` | position after filtering, 1 = most negative |
| `ticker_a`, `ticker_b` | the pair, alphabetical |
| `corr` | correlation of daily returns in the ranking window |
| `corr_prior` | same, over the equally long window just before (out of sample) |
| `stable` | `corr < 0` and `corr_prior < 0` |
| `n` | returns both tickers have in common in the window |
| `t_stat`, `p_value` | significance of the correlation, two-sided |
| `significant_sidak` | `p_value` under the Sidak threshold for the number of pairs tested |
| `corr_first_half`, `corr_second_half` | correlation over each half of the window (detail) |
| `ret_a_recent`, `ret_b_recent` | each ticker's return over the last `--recent` closes |

The terminal shows the same columns under short names (`prior`, `stab`,
`sidak`, `half1`, `half2`, `ret_A`, `ret_B`).

### Columns: delayed mode

| Column | Meaning |
|--------|---------|
| `rank` | position after filtering, 1 = strongest |
| `leader`, `follower` | the follower's return on day t tracks the leader's on day t minus the lag |
| `lag_days` | the delay, 1 to `--max-lag` trading days |
| `strength` | robust strength: the weaker of the two correlations below, 0 if they disagree in sign |
| `corr_lag` | Pearson correlation at that lag, ranking window |
| `corr_lag_rank` | Spearman (rank) correlation at that lag, ranking window |
| `corr_same_day`, `corr_same_day_rank` | Pearson and Spearman with no delay |
| `corr_reverse`, `corr_reverse_rank` | the other direction at the same lag |
| `corr_lag_prior`, `corr_lag_prior_rank` | Pearson and Spearman at that lag over the window before |
| `stable` | the prior-window robust strength is non-zero and has the same sign (a coin flip by chance) |
| `sign_flip` | same-day and lagged correlations have opposite signs |
| `n` | overlapping pairs of returns at that lag |
| `t_stat`, `p_value` | significance of the rank correlation, two-sided |
| `significant_sidak` | `p_value` under the Sidak threshold for the number of correlations tested |
| `ret_leader_recent`, `ret_follower_recent` | each ticker's return over the last `--recent` closes |

The terminal shows `strength`, `corr`, `rank`, then the robust strength of the
same-day link (`day0`), the reverse direction (`revrs`) and the prior window
(`prior`), then `stab`, `flip`, `n`, `p_val` and `sidak`. A sign-less `0.000`
in `day0`, `revrs` or `prior` means Pearson and rank disagreed in sign, so
there is no robust link there.

### Files a scan leaves

Each run writes four files for its output name (default
`data/inverse_pairs.csv` or `data/lagged_pairs.csv`; any `--out` path gives
one more set), replaced whole at each run:

| File | Content |
|------|---------|
| `<name>.csv` | the top `--top` rows, as printed |
| `<name>.all.csv` | every tested pair in ranking order (about 125,000 rows for the S&P 500, 24 MB or 38 MB), with a `qualifying` flag that is true for the pairs the run's filters kept |
| `<name>.closes.csv` | the adjusted closes the scan used, one column per ticker |
| `<name>.meta.json` | the mode, settings, both windows, what was tested, the run time, and whether the last bar was still forming |

Only the latest scan per name is kept; use a different `--out` name to keep
a scan. The web page below reads these files.

## Web page

```
.venv\Scripts\python run_ui.py
```

Opens `http://127.0.0.1:8765/` in your browser and serves it until Ctrl+C.
It lists every scan saved in `data/` (both modes, and any other `--out`
name) and shows every tested pair of the selected one, not only the rows
printed in the terminal:

- it starts on the pairs the run kept; untick that to see all of them;
- click a column header to sort (again to reverse), type part of a ticker,
  set a minimum strength or correlation, tick `stable` or `significant` and,
  for delayed pairs, `not a sign flip` or a given lag (the menu offers what
  the scan's `--max-lag` allowed);
- pages of 100; the scan, filters, sort, page and selected pair live in the
  address, so a bookmark or a reload shows the same table;
- the lines above the table repeat what the scan did and found: both
  windows, pairs tested, tickers excluded, kept and significant counts with
  the Sidak threshold, the chance count for delayed pairs, and any warning
  the scan raised.

Click a row to see the pair in the data the scan used. The detail panel
shows, from the scan's `*.closes.csv`:

- a scatter of the returns the scan correlated, one point per day: for
  inverse pairs the two tickers' returns on the same day, for delayed pairs
  the leader's return `lag_days` days earlier against the follower's. A
  point is kept only where both returns exist, as in the scan, so the points
  labelled ranking window are the scan's own sample for the pair: their
  number is its `n`. They are drawn on top in blue, the window before in
  orange and the other days in grey. Each axis reaches to the bulk of its own
  returns, so one wild day does not squeeze the rest; the few days beyond are
  drawn hollow on the edge;
- both tickers' adjusted closes rebased to 100 on the first date they
  share, the prior window shaded and the ranking window labelled, with the
  scan's equal-weight market as a dashed line that can be switched off;
- the row's statistics in full.

The page follows the system's light or dark setting. In a narrow window the
detail panel moves below the table and a click on a row brings it into view.
A scan saved without its prices shows its statistics and a note instead of
the charts.

Options: `--port` (default 8765), `--data DIR` (another folder of scans),
`--no-browser`. The page listens on `127.0.0.1` only, answers requests sent
to its own address only, and reads nothing but the scan files. It needs no
dependency beyond the ones already installed and loads nothing from the
network.

### Example: inverse mode

Real output on 2026-12-03 for the S&P 500, window 2026-06-05 to 2026-12-03
(126 daily returns), first five of 25 rows:

```
 #  A     B       corr   prior  stab    n  t_stat    p_val  sidak   half1   half2  ret_A(5d)  ret_B(5d)
 1  BRO   KEYS  -0.696  -0.156   yes  126  -10.78  1.6e-19    yes  -0.747  -0.662      -3.6%     +13.2%
 2  BRO   TER   -0.676  -0.198   yes  126  -10.20  4.1e-18    yes  -0.728  -0.634      -3.6%     +20.2%
 3  AJG   KEYS  -0.659  -0.152   yes  126   -9.75  5.2e-17    yes  -0.691  -0.640      -1.6%     +13.2%
 4  AJG   TER   -0.652  -0.206   yes  126   -9.59  1.3e-16    yes  -0.678  -0.632      -1.6%     +20.2%
 5  BRO   FLEX  -0.639  -0.290   yes  126   -9.25  8.2e-16    yes  -0.678  -0.614      -3.6%     +19.2%

Pairs tested: 125,250 across 501 tickers; excluded, too few returns in the window: AES, VYLR
Median pairwise correlation: +0.160; negative: 32,156; stable: 15,882
Sidak threshold for 125,250 tests: p < 4.10e-07 (about |corr| >= 0.433 at the typical overlap)
Ranking window: 2026-06-05 to 2026-12-03 (126 daily returns)
Prior window for stab: 2025-12-03 to 2026-06-04 (126 daily returns)
```

### Example: delayed mode

Same day and universe, `--mode lagged`, first five of 25 rows:

```
 #  leader  follower  days  strength    corr    rank    day0   revrs   prior  stab  flip    n    p_val  sidak
 1  PCAR    MRVL         1     0.396  -0.396  -0.400  +0.176  +0.016  -0.132   yes   yes  125  3.7e-06    no
 2  XEL     TDG          2     0.393  +0.393  +0.416  +0.165  -0.065  +0.117   yes    no  124  1.6e-06     no
 3  SYF     MDT          5     0.390  +0.390  +0.403  +0.288  +0.112  -0.134    no    no  121  4.7e-06     no
 4  CF      IVZ          2     0.387  +0.399  +0.387  -0.280  +0.098  -0.169    no   yes  124  9.0e-06     no
 5  LUV     UBER         5     0.384  +0.384  +0.424  +0.311  +0.127  +0.022   yes    no  121  1.3e-06     no

Delayed pairs: 1,252,500 leader-follower-lag correlations tested (lags 1 to 5) across 501 tickers; excluded, too few returns in the window: AES, VYLR
Median of each pair's best strength: 0.153 | Sidak threshold for 1,252,500 tests: p < 4.10e-08 (about |rank corr| >= 0.470); 0 of the 471 qualifying pairs clear it
Chance check: 471 pairs pass the strength 0.30 and edge filters; about 267 would pass in a copy of the same returns with no timing link between tickers
Of the 25 shown: stable 15 (50% by chance); same sign and prior strength >= 0.20: 0 (at most about 0.3 by chance); 17 distinct leaders, most frequent PCAR (7 rows)
Ranking window: 2026-06-05 to 2026-12-03 (126 daily returns)
Prior window for stab: 2025-12-03 to 2026-06-04 (126 daily returns)
```

## Interpreting results

### Inverse mode

- **Read `sidak` and `stab` before the rank.** Ranking alone rewards noise: the
  most negative of 125,000 sample correlations are extreme even under pure
  chance. `sidak = yes` means the correlation clears a family-wise 5% bar
  (p < 4e-7, about |corr| >= 0.43 with 126 returns). `stab = yes` means the
  pair was also negatively correlated in the window *before* the ranking one,
  which the ranking did not look at. The footer shows that prior window, or
  says when it is shorter or missing.
- **`corr` is on raw daily returns.** Both tickers' moves include the market's
  move. A negative pair is often a sector or factor split (the example above
  is semiconductors and electronics against defensive financials and
  services), not a company-specific relationship. Market-adjusted correlation
  is on the icebox.
- **Today's constituents, past prices.** The universe is the current S&P 500
  list, so companies removed from the index recently are missing
  (survivorship bias). Recent additions have short histories: they are
  excluded under `--min-periods` returns, show a smaller `n` and `n/a`, or
  have their pairs counted as skipped when the overlap is too small.
- **The last bar may be today's, still forming.** The `Prices:` line says so
  when the scan runs during US market hours; that bar feeds `corr` and the
  recent returns.
- **p-values are approximations.** They are two-sided and match
  `scipy.stats.pearsonr`, but assume independent, normally distributed returns.
  Daily returns have fat tails and volatility clusters, so one earnings jump
  can drive both `corr` and its p-value.

### Delayed mode

- **Expect mostly noise in a same-market universe.** On 2026-12-03, 471 of
  125,250 S&P 500 pairs reached the default strength of 0.30, and about 267
  would have in a copy of the same returns with no timing link between
  tickers (232 to 278 over five seeds). The real list holds more than chance
  would produce, but the excess is largest at lag 1, where 106 of the 146
  pairs are next-day reversal patterns. None of the 471 cleared the Sidak bar
  (|rank correlation| >= 0.47 over 1.25 million tests; the smallest p-value
  was 4.5e-07 against a bar of 4.1e-08). The table above is a list of
  candidates, not discoveries.
- **Read the footer's chance line and persistence line first.** The chance
  check reruns the scan on a copy of the same returns in which each ticker's
  idiosyncratic moves are re-timed (its market-driven part is kept). Pairs
  whose two re-timings fall within the lag range are left out of the count,
  because they would keep a shifted copy of their same-day link, and the count
  is scaled up to all pairs. If about as many pairs pass in the copy as in the
  real data, the hits are consistent with noise. The check is skipped below 10
  tickers, where the market part of the copy would be made of the pair's own
  returns. `stab` alone is a coin flip (50% by chance); the count with a prior
  strength of at least 0.20 is compared with the most that chance would
  produce.
- **Short windows are much noisier.** With 126 returns about 0.2% of
  unrelated pairs reach 0.30; with 60 returns about 15% do (63 of 435 pairs
  among 30 unrelated synthetic tickers). Lower `--lookback` only with a
  reason, and raise `--min-abs-corr` when you do.
- **`strength` is deliberately conservative.** Ranking by Pearson alone would
  put outliers first: among S&P 500 pairs with a Pearson lagged correlation of
  0.40 or more, the median rank correlation at the same lag was 0.16. The
  p-value is computed from the rank correlation for the same reason.
- **A leader in many rows is one phenomenon.** In the example PCAR leads seven
  of the 25 rows, all with `flip` set: it moves with its partners the same day
  and against them the next, and its own returns mean-revert day to day. Check
  such a ticker's data before trusting the pattern. Nearly half of the
  qualifying pairs (226 of 471) were reversal patterns like this.
- **The edge filter.** By default a pair is kept only if its lagged strength is
  at least its same-day strength and the reverse direction's strength at the
  same lag, so a pair that is mainly synchronous is not reported as delayed.
  `--min-edge` widens that requirement.
- **Where a delay is plausible.** Between listings of the same company in
  markets with different closing times, along a supply chain, or between a
  commodity and its producer. Use `--tickers` for such candidates; the scan
  takes a few seconds for a handful of tickers.
- **Approximations.** The rank correlation's p-value uses the same t
  approximation as the Pearson one, which is least reliable far in the tail,
  where the Sidak bar sits: a pair that clears it deserves a permutation test
  before it is believed. The lag is chosen in the ranking window, so the prior
  window is the only untouched check.

## Results

Re-measured on 2026-12-25 (Windows 11, Python 3.12.10, pandas 3.1.2,
yfinance 1.9.0).

**Tests.** `python -m pytest --cov=inverted_finder --cov-report=term` gives
293 passed in 83 s and 98% line coverage (2,118 statements, 51 not covered).
`python run_scan.py --top 5` ran end to end against live Yahoo data (503 of
503 tickers, 18 s).

**Out-of-sample result.** The backtest is a walk-forward: each month-end the
pairs are ranked on the 126 daily returns ending that day, and traded the next
month only, 203 books, trading from 2010-01-04 to 2026-11-30 (first ranking
window ends 2009-12-31, last 2026-10-30). There is no single train/test date:
every month is out of sample for its own ranking. On the frozen history
`backtest_history_2026-12-04` (25 pairs, open execution, 10 bps, the weaker
hedge of each strategy), `python run_backtest.py` printed:

| Strategy | above cash a year | Sharpe | 95% interval |
|---|---|---|---|
| Delayed pairs | -12.1% | -5.40 | [-5.89, -4.91] |
| Inverse pairs | -32.3% | -6.68 | [-7.18, -6.18] |
| The pairs rule | -0.5% | -0.18 | [-0.66, 0.29] |
| SPY, same sessions | +12.2% | 0.76 | [0.28, 1.24] |

Persistence of the correlation, the quantity the scans rank on, over the 203
books:

- Delayed pairs: 4,905 pairs, formation strength median 0.333, correlation
  the next month median -0.007; above 0.2 for 19% of the pairs, below -0.2
  for 21%.
- Inverse pairs: 5,075 pairs, formation correlation median -0.182, next month
  median -0.011; 48% stayed negative.

So the strongest pairs of one window carry no correlation into the next
month, and none of the three strategies beats SPY. These are the same
figures as the Backtests section; this run reproduces them to the digit. The
random-book bands of that section come from `--baselines 2000` (about 90
minutes) and were not re-run.

**Multiple testing and look-ahead.** Each month ranks about 125,000 pairs
and keeps the strongest 25, so the formation figures are inflated by
selection; that is why the persistence is measured on the following month and
not on the ranking window. The rankings use only data up to the ranking date
and a stock counts only after it joined the index. What remains: the
universe is today's S&P 500 (survivors only, which flatters long positions)
and sectors are those of the freeze date.

Reproduce: `python run_backtest.py --download` freezes a new history (Yahoo
revises adjusted prices, so a new freeze moves the figures slightly; the
history behind the table above is in `data/`, which git ignores), then
`python run_backtest.py`.

## Backtests

Three monthly strategies built from the scans were backtested along
[docs/backtest-protocol.md](docs/backtest-protocol.md), which was committed
before any strategy return was computed. S&P 500 constituents, January 2010
to November 2026 (203 monthly books), long/short and market-neutral, hedged
with SPY and with the equal-weight universe of the month's eligible stocks.

**Over 2010 to November 2026, none of the three beat the S&P 500 or
improved a holding of it.** Under the protocol's rule, fixed in advance,
the verdict on each is "no evidence that it adds value".

| Headline: 25 pairs, open execution, 10 bps | above cash | Sharpe | 95% interval | random books | sector-matched books |
|---|---|---|---|---|---|
| Delayed pairs | -12.1% a year | -5.40 | [-5.89, -4.91] | -4.35 | -4.36 |
| Inverse pairs | -32.3% a year | -6.68 | [-7.18, -6.18] | -7.35 | -7.32 |
| The pairs rule | -0.5% a year | -0.18 | [-0.66, 0.29] | +0.11 | -0.00 |
| SPY, the same sessions | +12.2% a year | 0.76 | [0.28, 1.24] | | |

Sharpe is the annualised mean of daily returns above cash over their
standard deviation, here on the book's weaker hedge. A band's figure is the
98.3rd percentile of that Sharpe over 2,000 random books run through the same
engine.

- **Delayed pairs.** The link does not hold out of sample: a formation
  strength of 0.333 at the median against a next-month correlation of
  -0.007. The book turns over 124 times its capital a year and loses about
  12% a year to that; even at zero cost it earns -0.9% a year unhedged
  (hedged with the equal-weight universe, -0.5%, a cell that still pays
  0.5% a year to hedge). It does worse than 93% of its random books and
  95% of its sector-matched ones: the strongest pairs were chosen no better
  than at random.
- **Inverse pairs.** Nearly all of it is cost: 363 times its capital a year,
  36% a year at 10 bps, on a gross return near zero (-0.8% a year at zero
  cost unhedged; hedged with SPY -2.7%, that cell still paying 0.7% a year
  to hedge). The pairs do not stay inverse: -0.182 at the median in the
  formation window, -0.011 the next month. The book is above both its bands
  only because random inverse books did worse still (a lower Sharpe of about
  -8.1 at the median). Those books hold mostly pairs that move together and
  turn over less (309 and 335 times a year against 363), so that band is not
  a like-for-like comparison.
- **The pairs rule.** A small gain before costs, +1.8% a year unhedged,
  that a 10 bps cost more than eats: the break-even is +8.7 bps unhedged
  and +7.1 bps on the weaker hedge. At zero cost it would earn +1.2% a year
  on the weaker hedge, Sharpe 0.45 [-0.03, 0.93] (unhedged +1.5%, 0.52
  [0.05, 1.00]). It is inside its bands (ahead of 60% of the random books
  and 85% of the sector-matched ones, short of the 98.3rd percentile):
  choosing the most correlated pairs did not set it apart from chance.

The grid holds no verdict. Its best cells are the pairs rule with 25 pairs,
at zero cost, with entry at one sigma under the close execution: Sharpe 0.69
on the weaker hedge. Judged that way no cell of the grid reaches SPY's 0.76,
and at 10 bps none is above zero. A zero-cost cell pays nothing on its
stocks' changes of position; the hedge's own 1 bp a unit stays, about 1 bp
a year for the pairs rule and 27 to 163 bp a year for the two one-day
strategies, whose hedge changes every session.

```
python run_backtest.py --download                  # once: freeze the history under data/
python run_backtest.py                             # every strategy at the headline setting
python run_backtest.py --strategy pairs --grid     # one strategy, and the whole grid
python run_backtest.py --baselines 2000            # the verdict: about 90 minutes on 14 processes
```

Each strategy writes `data/backtest_<strategy>_{measures,months,pairs}.csv`.
`--grid` adds `data/backtest_grid.csv` (24 settings a strategy, no verdict in
it); `--baselines` adds `data/backtest_baselines.csv` and
`data/backtest_verdict.csv`.

Limits, printed with every result: the universe is survivors only, so
long-side returns are flattered and spreads that never closed are missing;
daily bars; no borrow availability, taxes or market impact beyond the fixed
cost; a band is a null of random selection, not of a zero Sharpe; the delayed
strategy holds one leg of each pair, so its returns are on half the gross
exposure of the other two; there is no financing term on a net position; the
sectors are those of the day the history was frozen, applied back through
the years. Over 16.9 years the standard error of a Sharpe is about 0.24, so "no
evidence of an edge" is not "no edge". The verdict covers this universe,
these rules and this period. Nothing here is automated for live trading.

## Tests

```
.venv\Scripts\python -m pytest
.venv\Scripts\python -m pytest --cov=inverted_finder --cov-report=term   # with coverage
```

All tests run offline: a fixture blocks Python sockets and replaces
`yfinance.download` and `requests.get` with raising stubs, and every test
feeds the network seams its own seeded fake data.

The web page's server and JSON API are tested like the rest. Its script
(`inverted_finder/static/app.js`) has no automated tests: it is syntax-checked
with `node --check` and has to be looked at in a browser after a change.

## Project layout

```
run_scan.py               command line entry point
run_ui.py                 local web page over the saved scans
run_backtest.py           the monthly strategies backtested, along docs/backtest-protocol.md
inverted_finder/
  cli.py                  options and orchestration
  universe.py             S&P 500 loader, ticker lists and files
  provider.py             daily closes from Yahoo (the only price network call)
  analytics.py            inverse pairs: returns, correlations, pair statistics (pure)
  lagged.py               delayed pairs: leader, follower and lag (pure)
  report.py               terminal tables, summaries, CSV, the files a scan leaves (pure)
  webui.py                the web page's server and JSON API over those files
  static/                 the page itself: HTML, a style sheet and a script, no framework
  config.py               paths and endpoints
  history.py              a frozen daily history of opens and closes: download, freeze, load
  formation.py            each month-end ranked on the data that existed then (pure)
  backtest.py             the engine: positions, costs, hedges, measures (pure)
  strategies.py           the three monthly strategies (pure)
  runner.py               a library of books, one run, the protocol's grid (pure)
  baselines.py            random and sector-matched books (pure)
  assessment.py           the factor check, the overlay, the verdict (pure)
  backtest_report.py      the backtest's tables and CSV files (pure)
universe/sp500.txt        dated offline snapshot of the constituents
docs/backtest-protocol.md the rule the backtests follow, fixed before any result
tests/                    pytest, network-free; tests/mutations/ breaks one rule at a time
docs/work/                work register (stories, definition of done)
```

## Data sources

- **Wikipedia, [List of S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)**
  (plain `GET`, no auth). Fetched on the first run with a descriptive
  `User-Agent`, as Wikipedia's user-agent policy asks, then reused from the
  cache at `data/sp500.csv` (gitignored); `--refresh-universe` fetches it
  again. A damaged cache file is ignored and the list is fetched again. When
  Wikipedia is unreachable or its layout changes, the tool falls back to the
  committed snapshot `universe/sp500.txt` and warns with its fetch date. Share
  classes are converted to Yahoo's format (`BRK.B` becomes `BRK-B`).
- **Yahoo Finance daily bars, through [yfinance](https://github.com/ranaroussi/yfinance)**
  (unofficial `query1`/`query2.finance.yahoo.com` endpoints, no API key;
  yfinance handles the cookie/crumb handshake). Downloads use `auto_adjust=True`,
  so each `Close` is split- and dividend-adjusted. Observed on 2026-12-03: 503
  tickers in one batch took about 10 seconds with no rate limiting.
  yfinance logs per-symbol failures instead of raising them, so a symbol comes
  back as an all-NaN or absent column and is reported as missing; its own
  diagnostics (unknown, delisted) still print to stderr. Such symbols are not
  retried. When the logged reason is a rate limit, the missing symbols are
  retried up to 4 attempts (waits of 2, 4 and 8 seconds); if some are still
  missing the run continues with a warning, and if all are, it fails. Being
  unofficial, the API can change without notice.
- **The day's data moves in the evening.** Observed on 2026-12-03 for the S&P
  500: the 18:40 download had that day's close for all 503 tickers, the 21:00
  download had it for none, and the 23:16 download had it again with one
  ticker gone entirely (TECH) and small changes elsewhere (501 then 500
  retained tickers). A scan drops rows where no ticker has a close and warns
  when business days after the last close have no prices; compare scans run
  at the same time of day.

## Work register

Stories, status and the icebox live in [docs/work/README.md](docs/work/README.md);
project conventions for agent sessions are in [AGENTS.md](AGENTS.md).
