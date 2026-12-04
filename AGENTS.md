# InvertedFinder

Ranks pairs of stocks whose daily returns are linked, in two modes. `inverse`
("inverse pairs"): pairs that move in opposite directions. `lagged` ("delayed
pairs"): a leader whose returns are tracked by a follower one to five days
later. Both load a universe (S&P 500 by default, or any ticker list), download
recent daily adjusted closes from Yahoo Finance, rank with reliability
statistics over a lookback window, and print the table / write a CSV. Python
CLI, no API key.

## Work register

- Stories live in `docs/work/items/US-XXX.md`. Edit them directly; update
  `Status` as work moves.
- Before minting a new ID, scan `docs/work/items/` and `docs/work/archive/`;
  IDs are stable (`US-012`) and never reused.
- `docs/work/README.md` is the index (items, epics, icebox, archive).
- A story is Done only per `docs/work/definition-of-done.md`.
- Never delete `docs/agile/` or `docs/work/archive/`.

## Conventions

- Data lives in `data/` (gitignored): `sp500.csv` (constituent cache),
  `inverse_pairs.csv` and `lagged_pairs.csv` (latest scan of each mode).
- Pure logic (analytics, lagged, report, universe parsing) is network-free and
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
- Settings and thresholds are validated before anything is downloaded; the
  delayed-only options (`--max-lag`, `--min-edge`) are a usage error in the
  inverse mode.
- Delayed mode ranks by robust strength (the weaker of Pearson and Spearman,
  0 on a sign clash), takes significance from the rank correlation (exact
  Spearman; a ticker with gaps is ranked again over the rows it shares), and
  applies the edge filter to robust strengths on both sides. `stable` (same
  sign in the prior window) is a coin flip by chance: the prior magnitude and
  the chance check are the evidence.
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
