# InvertedFinder

Finds stock pairs that move in opposite directions. It loads a universe (the
S&P 500 by default, or any ticker list), downloads recent daily adjusted closes
from Yahoo Finance, ranks every pair by daily-return correlation over a
lookback window, and reports the most negative ("inverse") pairs with
reliability statistics in the terminal and in a CSV.

Nothing here is investment advice.

## How it works

1. **Universe**: the S&P 500 constituents from Wikipedia (cached, with a dated
   offline snapshot), or your own `--tickers` list or ticker file.
2. **Prices**: daily closes from Yahoo Finance through yfinance,
   split- and dividend-adjusted, covering two lookback windows.
3. **Ranking**: for every unordered pair, the correlation of daily returns over
   the last `--lookback` days, most negative first.
4. **Reliability**: an out-of-sample check (`stable`), a two-sided p-value and a
   Sidak-corrected significance flag, because with ~125,000 pairs the most
   negative correlations are partly sampling noise. Pairs whose histories
   overlap too little are counted as skipped, not silently dropped.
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
python run_scan.py                                        # S&P 500, last 126 daily returns
python run_scan.py --tickers SPY,SH,AAPL,MSFT             # your own list
python run_scan.py --universe my_tickers.txt              # one per line, or the first CSV column
python run_scan.py --lookback 60 --top 50 --stable-only   # shorter window, more rows, persistent pairs only
python run_scan.py --min-abs-corr 0.3 --out results/pairs.csv
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--universe` | `sp500` | `sp500`, or the path of a ticker file |
| `--tickers` | | comma-separated tickers; skips the S&P 500 list |
| `--refresh-universe` | off | fetch the S&P 500 list again even if cached |
| `--lookback` | 126 | daily returns in the ranking window |
| `--recent` | 5 | closes spanned by the recent-return columns |
| `--top` | 25 | pairs to print and write |
| `--min-periods` | 60 | returns a ticker needs in the window to be ranked |
| `--min-abs-corr` | 0.0 | keep only pairs with `corr <= -VALUE` |
| `--stable-only` | off | keep only pairs also negatively correlated in the window before |
| `--out` | `data/inverse_pairs.csv` in the project folder | CSV output path (parents are created) |

A ticker file has one ticker per line, or the first column of a CSV; `#`
starts a comment and a `Ticker`/`Symbol` header row is ignored. Tickers use
Yahoo's own format (`BRK-B`, `VOD.L`).

### Columns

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

### Example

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

## Interpreting results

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

## Tests

```
.venv\Scripts\python -m pytest
```

All tests run offline: a fixture blocks Python sockets and replaces
`yfinance.download` and `requests.get` with raising stubs, and every test
feeds the network seams its own seeded fake data.

## Project layout

```
run_scan.py               command line entry point
inverted_finder/
  cli.py                  options and orchestration
  universe.py             S&P 500 loader, ticker lists and files
  provider.py             daily closes from Yahoo (the only price network call)
  analytics.py            returns, correlations, pair statistics (pure)
  report.py               terminal table, summary, CSV (pure)
  config.py               paths and endpoints
universe/sp500.txt        dated offline snapshot of the constituents
tests/                    pytest, network-free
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

## Work register

Stories, status and the icebox live in [docs/work/README.md](docs/work/README.md);
project conventions for agent sessions are in [AGENTS.md](AGENTS.md).
