# InvertedFinder

Finds stock pairs that move in opposite directions. It loads a universe (the
S&P 500 by default, or any ticker list), downloads recent daily adjusted closes
from Yahoo Finance, ranks every pair by daily-return correlation over a
lookback window, and reports the most negative ("inverse") pairs with
reliability statistics in the terminal and in a CSV.

**Status: under construction.** Progress is tracked in
[docs/work/README.md](docs/work/README.md).

Nothing here is investment advice.
