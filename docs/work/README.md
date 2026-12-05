# Work register — InvertedFinder

CLI that ranks stock pairs whose daily returns are linked: moving in opposite
directions ("inverse pairs") or following each other with a delay ("delayed
pairs", one leader and follower). By default across the S&P 500; prints the
result, writes a CSV and leaves the files a local web page can browse.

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
| [US-008](items/US-008.md) | Keep every tested pair, the prices and the settings of a scan | 2 | Done |
| [US-009](items/US-009.md) | Browse a scan's results in a local web page | 5 | Done |
| [US-010](items/US-010.md) | See a pair's prices from the page | 3 | Done |
| [US-011](items/US-011.md) | One frozen price history that every backtest runs on | 3 | Done |
| [US-012](items/US-012.md) | Each month ranked with the data that existed then | 5 | Done |
| [US-013](items/US-013.md) | A book's results measured like a fund's, next to the S&P 500 | 5 | Done |
| [US-014](items/US-014.md) | The delayed-pair strategy backtested month by month | 5 | Done |
| [US-015](items/US-015.md) | The inverse-pair strategy backtested month by month | 5 | Done |
| [US-016](items/US-016.md) | The pairs rule backtested as a yardstick | 5 | Done |
| [US-017](items/US-017.md) | A verdict on whether the strategies beat the S&P 500 | 8 | Done |

The backtests (US-011 to US-017) follow [docs/backtest-protocol.md](../backtest-protocol.md),
which was committed before any strategy return was computed and holds the
rule the results are judged by. The verdict, on 2026-12-05: over 2010 to
November 2026 none of the three strategies beat the S&P 500 or improved a
holding of it; the protocol's words are "no evidence that it adds value".
The figures and the limits are in
the README's "Backtests" section and in US-017.

## Epics / icebox

- **Market-adjusted correlation** (icebox): strip the common market factor
  (regress on SPY) before pairing, so "inverse" means inverse beyond what the
  market explains.
- **Rolling-window stability** (icebox): correlation across several
  overlapping windows per pair, to show whether a relationship persists.
- **Scheduled scans and alerts** (icebox): Windows Task Scheduler run with a
  notification when a new pair enters the top-K.
- **Shareable HTML report** (icebox): export one scan as a standalone HTML
  file to send to someone; the local web page (US-009) needs its server.
- **Run scans from the web page** (icebox): a form that starts a scan with the
  chosen options and shows the result when it finishes.
- **Browse past scans** (icebox): keep each run in its own folder instead of
  only the latest one per output name.
- **Rolling correlation panel** (icebox): under a pair's chart, the
  correlation over a moving window, to see when a relationship held.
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
