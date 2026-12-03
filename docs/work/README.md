# Work register — InvertedFinder

CLI that ranks stock pairs whose daily returns are linked: moving in opposite
directions ("inverse pairs") or following each other with a delay ("delayed
pairs", one leader and one follower). By default across the S&P 500; prints
the result and writes a CSV.

## Items

| ID | Title | Points | Status |
|----|-------|--------|--------|
| [US-001](items/US-001.md) | Load the S&P 500 universe or a custom ticker list | 3 | Done |
| [US-002](items/US-002.md) | Download recent daily adjusted prices for the universe | 3 | Done |
| [US-003](items/US-003.md) | Rank inverse pairs by return correlation | 5 | Done |
| [US-004](items/US-004.md) | Print the ranked table and export it to CSV | 3 | Done |
| [US-005](items/US-005.md) | Run the full scan from the command line with configurable options | 3 | Done |
| [US-006](items/US-006.md) | Rank delayed pairs (one ticker follows another) | 5 | Done |
| [US-007](items/US-007.md) | Run a delayed-pair scan from the command line | 3 | Done |

## Epics / icebox

- **Market-adjusted correlation** (icebox): strip the common market factor
  (regress on SPY) before pairing, so "inverse" means inverse beyond what the
  market explains.
- **Rolling-window stability** (icebox): correlation across several
  overlapping windows per pair, to show whether a relationship persists.
- **Scheduled scans and alerts** (icebox): Windows Task Scheduler run with a
  notification when a new pair enters the top-K.
- **HTML report or dashboard** (icebox): standalone HTML page or FastAPI view
  with a normalized-price chart per pair.
- **Inverse-pair hedge backtest** (icebox): how the top-K pairs from a past
  scan behaved afterwards.
- **Other universes** (icebox): TSX, sectors, crypto — any Yahoo ticker list
  already works through `--tickers` / `--universe FILE`.
- **Same-day price cache** (icebox): store closes per run date so reruns and
  checks do not refetch from Yahoo; must handle the partial intraday bar.
- **Robustness to fat tails in the inverse mode** (icebox): the delayed mode
  already ranks by the weaker of Pearson and Spearman; do the same for inverse
  pairs.
- **Control over the forming bar** (icebox): an `--end DATE` option, and an
  option to drop today's bar while the US session is open.
- **Delayed pairs dominated by the same-day link** (icebox): the delayed mode
  only returns pairs whose lagged correlation is at least as strong as the
  same-day one; cross-market listings (ADR and home listing) often have both.

## Archive

No collisions. `docs/work/archive/` does not exist yet; there is no prior
`docs/agile/` pack.
