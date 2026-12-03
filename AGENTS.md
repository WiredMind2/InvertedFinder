# InvertedFinder

Ranks stock pairs whose daily returns move in opposite directions ("inverse
pairs"): loads a universe (S&P 500 by default, or any ticker list), downloads
recent daily adjusted closes from Yahoo Finance, ranks every pair by return
correlation over a lookback window with reliability statistics, and prints the
table and writes a CSV. Python CLI, no API key.

## Work register

- Stories live in `docs/work/items/US-XXX.md`. Edit them directly; update
  `Status` as work moves.
- Before minting a new ID, scan `docs/work/items/` and `docs/work/archive/`;
  IDs are stable (`US-012`) and never reused.
- `docs/work/README.md` is the index (items, epics, icebox, archive).
- A story is Done only per `docs/work/definition-of-done.md`.
- Never delete `docs/agile/` or `docs/work/archive/`.

## Conventions

- Data lives in `data/` (gitignored): `sp500.csv` (constituent cache) and
  `inverse_pairs.csv` (latest scan).
- Pure logic (analytics, report, universe parsing) is network-free and
  unit-tested; network code (`provider.fetch_closes`, the Wikipedia fetch in
  `universe.py`) is a thin wrapper. Tests never touch the network.
- Yahoo: daily bars via yfinance with `auto_adjust=True`, so `Close` is
  split/dividend-adjusted. yfinance logs per-symbol failures instead of
  raising them: a symbol Yahoo does not know comes back as an all-NaN or
  absent column and is reported as missing, not retried. A rate limit is
  detected from the reasons yfinance logs and only then retried. Unofficial
  endpoint: it can change without notice.
- The Wikipedia S&P 500 list needs a descriptive `User-Agent`; a damaged
  cache or a failed download falls back to the dated snapshot
  `universe/sp500.txt`.
- Tests stay offline by construction: `tests/conftest.py` blocks Python
  sockets and replaces `yfinance.download` and `requests.get` with raising
  stubs. A test that needs one patches its own fake.
- Results are statistics, not advice. With ~125k pairs the most negative sample
  correlations are mostly noise: read `significant_sidak` and `stable` before
  acting.
