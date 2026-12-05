# Backtest protocol

Written on 2026-12-04 and committed before any strategy return was computed.
The probes made before this file measured data coverage, formation
statistics, SPY's own return and the cash rate; none of them computed the
profit or loss of a trading rule. If this file changes later, the change is
a new commit with its reason, and results measured under the old text stay
labelled with the old text.

The question: would strategies built each month from the strongest
correlations have returned more than the S&P 500? The plan is built so that
either answer can be trusted. The facts measured before writing it point to
"no": the 25th strongest delayed pair has a strength of 0.31 to 0.39 in every
year since 2004, and strong inverse pairs hardly exist before 2016.

## Data

- One frozen file, `data/backtest_history_<download date>.csv.gz`: adjusted
  daily opens and closes from 2007 for the S&P 500 constituents of the
  download date, SPY (the benchmark) and BIL (the cash rate), with a manifest
  that holds each member's joining date and sector and the file's sha256.
- Every backtest reads that file and nothing else.
- The universe is survivors only: companies that left the index are absent.
  Nothing in this protocol can remove that bias; it is printed with every
  result.

## Books: monthly walk-forward, 203 of them

At each month-end from December 2009 to October 2026:

1. **Universe.** A stock counts when it joined the index before the
   formation window begins, all 126 daily returns of the window exist, and
   fewer than 30% of the window's days have an unchanged price. The joining
   date is looked up by ticker, never by position.
2. **Ranking.** Every pair is ranked on the 126 daily returns ending that
   day, nothing later. The ranking is the scan's own: for delayed pairs the
   robust strength (the weaker of Pearson and Spearman with the same sign),
   with the best direction and lag for each pair; for the same-day modes the
   Pearson correlation.
3. **Selection.** The N strongest, taken in rank order, each stock in at most
   one pair.
4. **Trading.** The following month only. A position carries over a
   month-end at cost only when it changes.

## Strategies

All long/short with fixed size: at most 1 unit of notional per selected pair,
so a stock's weight is at most 1/N of the book.

1. **Delayed pairs.** The N strongest leader-to-follower pairs, among pairs
   that do not lose to their same-day link or to the reverse direction. Each
   day the signal is the sign of the formation correlation times the
   leader's return k days earlier, divided by the leader's formation
   volatility. Long the follower above the threshold, short below its
   negative, flat between.
2. **Inverse pairs.** The N most negatively correlated pairs. Each day g is
   each leg's return yesterday divided by its formation volatility,
   differenced. Three direction rules: reversal, continuation, and, per
   pair, the one the formation window's own lag-1 autocorrelation of g
   suggests. The last is the headline; the other two are reported without a
   verdict.
3. **A correlation-selected pairs rule** (a yardstick for the engine, not
   the textbook pairs trade, which uses twelve months of formation and six
   of trading). The N most positively correlated pairs, leaving out pairs
   above 0.9. The spread is the difference of the prices normalised by
   their formation-window means. Open at 2 formation standard deviations,
   long the lower and short the higher; close when the spread crosses back
   through its mean.

## Execution

- **close** (reported): a position decided from a signal at the close of day
  s is held from that close. Strategies 1 and 2 earn close(s) to close(s+1);
  strategy 3 earns close to close for as long as it is held.
- **open** (headline): the position is entered at the next day's open.
  Strategies 1 and 2 earn that day's open to close; strategy 3 is held open
  to open until the day after its exit signal.
- Under **close**, the gross P&L of strategies 1 and 2 is reported split
  into its overnight part (close to open) and its intraday part (open to
  close).

## Costs

10 bps per unit of change in a stock's net position; 0.5% a year on short
notional; 1 bp per unit of change in the hedge. Costs are charged on the
change in each stock's net position, across pairs and across month-ends, so
a position that continues is not charged twice.

## Hedge

Each day the hedge units are minus the sum of position times formation-window
beta. Two variants, both reported: hedged with SPY, and hedged with the
equal-weight universe of the month's eligible stocks. The average net
exposure before hedging, and the realised beta and correlation to SPY after,
are printed.

## Measuring

- Returns are measured above the cash rate: the book's capital could
  otherwise sit in Treasury bills. Sharpe is the annualised mean of daily
  excess returns divided by their standard deviation.
- Each Sharpe comes with a 95% interval (its standard error is about 0.24
  over 16.9 years), each mean with a Newey-West t-statistic.
- Periods: the whole of 2010 to November 2026, 2010-2017, 2018-2026, and
  2019-2026, by which time 402 of today's members were already in the index.
- For reference, measured on 2026-12-04 from the same source: SPY with
  dividends returned 13.8% a year from 2009-12-31 to 2026-11-30 with a
  volatility of 17.1%, its excess return over cash a Sharpe of 0.76, and
  cash 1.37% a year.

## Baselines

- **Random books.** Each month, N random eligible pairs in place of the
  strongest, through the identical engine: each pair keeps its own best lag,
  direction, sign and autocorrelation rule from the formation window. Only
  which pairs are chosen is random.
- **Sector-matched books.** Each selected pair is replaced by a random
  eligible pair with the same two sectors.
- SPY and the equal-weight universe are printed beside them.

## Factor check

Each book's daily excess return is regressed on SPY and the eleven sector
returns built from the same history (equal weight, point in time). The
annualised intercept, with a Newey-West t-statistic, is the return left after
the market and the sectors.

## The verdict

Fixed here, before the first run. It applies to each strategy's headline
setting only, and uses the lower Sharpe of its two hedge variants.

- **Guard.** The Sharpe is above the 98.3rd percentile of 2,000 random books
  and of 2,000 sector-matched books. (98.3, not 95, because three strategies
  are tested: 0.95 to the power one third.)
- **Beats the S&P 500 at equal risk.** The guard holds, and the Sharpe is
  above SPY's 0.76. Scaled to the index's volatility, the book would have
  returned more than the index.
- **Improves an S&P 500 holding.** The guard holds, the first verdict does
  not, and SPY plus the book's excess return (weight 1) ends with a higher
  Sharpe and higher wealth than SPY alone, the book's excess return being
  positive in both halves of the period.
- **Otherwise: no evidence that it adds value.**

A null is worded "no evidence of an edge", never "no edge": over 16.9 years
the standard error of a Sharpe is about 0.24, so a true Sharpe of 0.3 could
hide in it.

## The grid

Fixed here and reported in full, with no verdicts outside the headline:

- N in {10, 25, 50};
- execution in {close, open};
- cost in {0, 10 bps};
- signal threshold in {0, 1 standard deviation} for strategies 1 and 2, and
  entry in {1, 2 standard deviations} for strategy 3.

The headline is N = 25, open, 10 bps, threshold 1 (entry 2). No setting is
promoted after seeing the results. A variant thought of afterwards is
labelled exploratory and never replaces the headline.

## Limits, printed with the results

Survivors only, so long-side returns are flattered and spreads that never
closed are missing; daily bars; no borrow availability, taxes or market
impact beyond the fixed cost; the verdict covers this universe, these rules
and this period. Nothing here is automated for live trading.

## Clarified on 2026-12-04, before the first strategy return

The engine was written after the text above was committed. Where that text
left room for more than one reading, the reading the engine implements is
fixed here, while no strategy's profit or loss had been computed. The only
figures measured by then were SPY's and cash's own (above) and the
equal-weight universe's: 17.2% a year with a volatility of 17.6%.

- **Size.** A pair that is fully on is long one unit of one stock and short
  one unit of the other. A book of N pairs has N units on each side, which
  is its capital: a stock's weight is at most 1/N of it and every return is
  on that capital. A book with fewer than N pairs holds fewer units; it is
  not scaled up.
- **The open execution, strategies 1 and 2.** They earn open to close, so
  they hold nothing overnight: a position is entered at an open and exited
  at that close. Entry and exit are both a change in net position, and both
  are charged. A short held only inside a session borrows nothing.
- **Borrow** accrues per calendar night on short notional held overnight,
  the hedge's short included.
- **When a cost is booked.** On the session it is paid in, except a book's
  entry at its formation close, which its first session carries. A position
  still held when the data ends is charged its exit.
- **A stock that stops trading** inside its month is held at its last price
  and earns nothing afterwards. This happens once in this history: Sandisk
  has no prices after 2026-11-19, in the book formed on 2026-10-30. Leaving
  it out of that book would have meant knowing in advance that it stops.
- **Unhedged, for information.** The book is also reported without a hedge.
  No verdict uses it: the verdict keeps the lower Sharpe of the two hedges.
- **The figures.** A year is 252 sessions, and returns a year are compound.
  The Sharpe's 95% interval is the Sharpe plus or minus 1.96 times the
  standard error of a Sharpe on independent daily returns,
  sqrt((1 + S²/2) / years). The Newey-West lag is Newey and West's automatic
  one, the whole part of 4(n/100)^(2/9). The worst drawdown is measured on
  wealth including cash. SPY's return above cash on a session is its return
  less that session's cash return; a book's is its profit and loss on its
  capital.

## The readings of the pairs rule, fixed on 2026-12-05 before its first return

Strategy 3's rule was written after the returns of strategies 1 and 2 had
been measured and before strategy 3's own had been computed on the history.
Its paragraph above left room for more than one reading. These are the
readings the code implements; none of them was chosen by a result.

- **The spread.** Each stock's closes over the formation window, the 126
  that end at the month-end, are divided by their own mean. The spread is
  the first stock's less the second's, so its mean over the window is zero;
  sigma is its sample standard deviation there, the measure used for a
  stock's formation volatility.
- **When it trades.** A pair opens only beyond the entry level, not at it,
  as the thresholds of strategies 1 and 2 are strict. It closes when the
  spread is back at zero from the side it opened from. A spread beyond the
  other entry level at that same close reopens the pair there.
- **Every close is read once.** A book reads the closes from its formation
  close to the close before its last session, and hands on what it holds.
  The next book reads that last close as its own formation close, on its
  own window: the rule closes the position there or lets it go on.
- **A pair not selected again** is closed where the next book's plan starts:
  at that close under "close"; at the next open under "open", its last
  night earned.
- **One unit a leg, every session.** A position keeps its units for as long
  as it is held, and each session earns that session's return on them. A
  holding therefore earns the sum of its sessions' returns, not what the
  same shares bought at entry and sold at exit would return: the two differ
  by the cross-terms of daily returns, a second-order amount. Strategies 1
  and 2 hold one session, where the question does not arise. A session a
  position sleeps into is paid on what the night made it worth, under both
  executions.
- **A stock the next book cannot trade**, no longer in its universe, is
  closed at that book's first point without its night.
- **The end of the data.** A position still held is charged its exit and
  earns nothing after the last close.

## The readings of the baselines, fixed on 2026-12-05 before any band was computed

The three headline books had been measured (US-014 to US-016) and no random
book had. The "Baselines" section above left room for more than one reading.
These are the readings the code implements; none of them was chosen by a
result.

- **Which pairs a random book draws from.** A mode's own ranked pairs, the
  table its strongest N are taken from, with the same exclusions (for the
  pairs rule, pairs above 0.9). They are taken in a random order until N are
  gathered, each stock in at most one of them: the selection's rule with
  chance in place of rank. Each pair keeps what the formation found for it:
  its lag and direction, the sign of its correlation, and the direction its
  own window suggests.
- **One book a month.** A random book is one draw of the 203 monthly books,
  its months drawn independently of one another. Draw k of a band is seeded
  with 20261204, k and the month's number, so that a rerun gives the same
  band.
- **Sector-matched.** Each selected pair, in rank order, is replaced by a
  random pair from the same table whose two sectors are the same two, in
  either order, and whose stocks are in no pair already placed. A selected
  pair with no such pair left is left out of that book, which then holds
  fewer pairs and is not scaled up; how many were left out is reported.
- **Each random book is measured as a headline book is:** at the headline
  setting, under both hedges, with the same engine, book by book in the
  order they trade. Its statistic is the lower Sharpe of its two hedges.
- **A band's 98.3rd percentile** is the linearly interpolated quantile of
  that statistic over the 2,000 books.
- **The halves of the period**, for the third verdict, are the first and the
  second half of the run's sessions.
- **Speed.** The baselines need about 24,000 runs of the engine, so the
  engine's event loop was rewritten to carry positions in an array instead
  of building a table for every event. Its rules did not change: run again,
  the three headline books printed every figure identically and their
  twelve files came out the same, the largest difference in any number
  being zero.

## The readings of the verdict, fixed on 2026-12-05 before any band or overlay figure

The three headline books had been measured, so their Sharpe under each
hedge is known and negative. No random book had been run, and no overlay
figure computed. "The verdict" above left room for more than one reading.
These are the readings the code implements.

- **The band a book is judged against** is formed over the book's own
  period, with its own N, execution and cost. A run that asks for fewer
  than 2,000 books a band says how many it used, and its verdict is a
  reading of that many.
- **Above** means strictly above, as a signal has to pass its threshold.
- **SPY's Sharpe** in the second verdict is SPY's over the run's own
  sessions on the same history: 0.76 over the whole period.
- **The overlay** adds the excess return of the book's lower variant, the
  one hedged with the instrument that gave it its lower Sharpe (SPY's when
  the two are equal), session by session to SPY's total return. Its Sharpe
  is above cash, its wealth is the compounded total return, and the halves
  are the first and the second half of the overlay's sessions, the first
  taking the whole part of half.
- **The factor check** is reported under both hedges and judges nothing.
- **A book without a Sharpe** under one hedge has no verdict: it fails the
  guard.

## Corrected on 2026-12-05, after a review of the code and before the run that is reported

The code was reviewed once the three headline books had been measured and
the bands had first been run. The review found three slips, none of which a
verdict depends on and none of which was chosen by a result: one is
arithmetic, one an inconsistency between two reference frames, one a rule
the code did not follow. They are corrected here, with their reasons, before
the run whose figures are reported; figures measured under the old text stay
labelled with it.

- **The Sharpe's standard error.** "The figures" above gives it as
  sqrt((1 + S²/2) / years), S the annualised Sharpe. That is the standard
  error of a Sharpe measured per period, and a year holds 252 periods: with
  the annualised Sharpe the second term is S²/(2 × 252). Near zero the two
  agree (about 0.24 over 16.9 years); at the delayed book's -5.40 the
  interval printed was 3.8 times too wide. No verdict uses the interval. The
  intervals quoted in US-014 to US-016 were measured under the old text and
  are reissued in US-017.
- **The equal-weight universe's reference frame.** Its "above cash" column
  held its whole return, and its "in all" return had cash compounded on
  top. It is now measured as SPY is: above cash is the return less that
  session's cash return, and in all is the return. The "17.2% a year"
  quoted above was measured through the old frame. The hedge instrument was
  never affected: it uses the universe's whole return.
- **A carried pair goes on only as the same pair.** The code compared
  stocks. A stock of a pair held at a month-end that turned up in a new
  pair, held the same way, was treated as going on holding, so the old
  pair's other leg could lose its last night, or the new pair's other leg
  be paid a night before it was bought. "A pair not selected again" is
  closed where the next book starts, whatever its stocks do next. The cost
  was right either way. How often it happened on this history, and what it
  moved, is in US-017.
- **A pair with a leg the next book cannot trade** is closed whole, both
  legs, at that book's first point and without its night: the rule holds
  pairs, not stocks. It did not happen on this history.
- **The hedge over a position's last night**, the one closed where the next
  book starts, is sized with the next book's betas, those of the hedge held
  from then on. The difference is second order.
- **Books without a Sharpe**, a random book that never traded under a
  hedge, are left out of their band; the report says how many.
- **Each band's turnover** is reported beside the headline's. A random book
  of the inverse strategy holds mostly pairs that move together, crosses its
  threshold less often and so trades less than the headline: its band
  measures how much a book trades as much as how well the pairs were chosen.
- **Two readings that stand, printed with the results.** The delayed
  strategy holds one leg of each pair, so a pair fully on costs 2 units of
  change a session against 4 for the other two strategies, and its returns
  are on half their gross exposure. A position earns its whole return while
  cash is earned on the whole capital: there is no financing term on a net
  position, a bias of the net exposure times the cash rate.

## Stated on 2026-12-05, after the run that is reported

A second review of the code, made after the run whose figures are reported,
found four points that the text above leaves unsaid. None of them changes a
rule, a figure or a verdict: each says what the code did in that run, and is
recorded here so that no later reading has to be guessed at.

- **The sectors are those of the download date.** The manifest holds each
  member's sector as it was on the day the history was frozen, and the
  sector-matched books and the factor check apply it to every year of the
  history. Only membership is point in time, through the joining date. A
  stock reclassified since 2010 is matched and regressed under its sector
  of 2026.
- **A stock without a sector** is a sector of its own in the sector-matched
  band. The code used to stop with an error on one; it no longer does. No
  member of the frozen history lacks a sector, so no band of the run
  reported is other than it would have been.
- **A zero-cost cell** of the grid pays nothing on a stock's change of
  position. The hedge's own 1 bp a unit stays: about 1 bp a year on the
  pairs rule's hedged cells, 27 to 142 bp a year on the delayed strategy's
  and 30 to 163 bp a year on the inverse strategy's, whose hedge changes
  every session. A hedged figure of those two at "zero cost" is net of it.
- **The verdict is for the protocol's whole period.** `--baselines` now
  refuses `--start` and `--end`, as it refuses `--top`, `--threshold`,
  `--execution` and `--cost-bps`: a verdict on part of the period is not
  the protocol's.
