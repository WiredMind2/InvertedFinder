# InvertedFinder

Finds stock pairs that move in opposite directions. It loads a universe (the
S&P 500 by default, or any ticker list), downloads recent daily adjusted closes
from Yahoo Finance, ranks every pair by daily-return correlation over a
lookback window, and reports the most negative ("inverse") pairs with
reliability statistics in the terminal and in a CSV.

**Status: under construction.** Progress is tracked in
[docs/work/README.md](docs/work/README.md).

Nothing here is investment advice.

## Data sources

- **Wikipedia, [List of S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)**
  (plain `GET`, no auth). Fetched once per run with a descriptive `User-Agent`,
  as Wikipedia's user-agent policy asks. The table is cached at `data/sp500.csv`
  (gitignored) and reused on later runs; `--refresh-universe` fetches it again.
  When Wikipedia is unreachable or its layout changes, the tool falls back to
  the committed snapshot `universe/sp500.txt` and warns with its fetch date.
  Share classes are converted to Yahoo's format (`BRK.B` becomes `BRK-B`).
- **Yahoo Finance daily bars, through [yfinance](https://github.com/ranaroussi/yfinance)**
  (unofficial `query1`/`query2.finance.yahoo.com` endpoints, no API key;
  yfinance handles the cookie/crumb handshake). Downloads use `auto_adjust=True`,
  so each `Close` is split- and dividend-adjusted. Observed on 2026-12-03: 503
  tickers in one batch took about 10 seconds with no rate limiting. A symbol
  Yahoo does not know comes back as an all-NaN column and is reported as
  missing. Being unofficial, it can rate-limit or change without notice, so a
  download that raises is retried up to 4 times (waits of 2, 4 and 8 seconds).
  The last bar is today's and is still forming during US market hours.
