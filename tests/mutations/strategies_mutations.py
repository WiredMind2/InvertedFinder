"""Break one rule of `inverted_finder/strategies.py` at a time, by rewriting
a line of its source, and check that a test notices each break.

    python tests/mutations/strategies_mutations.py

Exit status 0 when every break is noticed.
"""
import sys

import _runner
import test_strategies

PATH = _runner.ROOT / "inverted_finder" / "strategies.py"

BREAKS = {
    "the leader's return one session earlier than the pair's lag": (
        "earlier = history[len(history) - sessions - lag : -lag, leader]",
        "earlier = history[len(history) - sessions - lag - 1 : -lag - 1, leader]",
    ),
    "the leader's return one session later than the pair's lag": (
        "earlier = history[len(history) - sessions - lag : -lag, leader]",
        "earlier = history[len(history) - sessions - lag + 1 : -lag + 1, leader]",
    ),
    "the session's own return instead of close to close": (
        "traded = (1.0 + month.overnight) * (1.0 + month.intraday) - 1.0",
        "traded = month.intraday",
    ),
    "the formation's sign ignored": (
        "signal = np.sign(pair.correlation) * earlier / book.vol[leader]",
        "signal = earlier / book.vol[leader]",
    ),
    "the leader's volatility not divided out": (
        "signal = np.sign(pair.correlation) * earlier / book.vol[leader]",
        "signal = np.sign(pair.correlation) * earlier / 1.0",
    ),
    "the thresholds are inclusive": (
        "np.where(signal > threshold, 1.0, np.where(signal < -threshold, -1.0, 0.0))",
        "np.where(signal >= threshold, 1.0, np.where(signal <= -threshold, -1.0, 0.0))",
    ),
    "two units a pair": (
        "np.where(signal > threshold, 1.0, np.where(signal < -threshold, -1.0, 0.0))",
        "2.0 * np.where(signal > threshold, 1.0, np.where(signal < -threshold, -1.0, 0.0))",
    ),
    "the leader traded, not the follower": (
        "rows[:, follower] = np.where(",
        "rows[:, leader] = np.where(",
    ),
    "realised correlation not taken in the formation's direction": (
        "np.sign(pair.correlation) * np.corrcoef(earlier, history[-sessions:, follower])[0, 1]",
        "np.corrcoef(earlier, history[-sessions:, follower])[0, 1]",
    ),
    "realised correlation at a lag one session off": (
        "np.sign(pair.correlation) * np.corrcoef(earlier, history[-sessions:, follower])[0, 1]",
        "np.sign(pair.correlation) * np.corrcoef(history[len(history) - sessions - lag - 1 : -lag - 1, leader], history[-sessions:, follower])[0, 1]",
    ),
    "realised correlation of the leader with itself": (
        "history[-sessions:, follower])[0, 1]",
        "history[-sessions:, leader])[0, 1]",
    ),
}

if __name__ == "__main__":
    sys.exit(1 if _runner.check(test_strategies, "strategies", BREAKS, PATH, "inverted_finder") else 0)
