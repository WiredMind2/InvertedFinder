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
    "delayed: the leader's return one session earlier than the pair's lag": (
        "earlier = history[len(history) - sessions - lag : -lag, leader]",
        "earlier = history[len(history) - sessions - lag - 1 : -lag - 1, leader]",
    ),
    "delayed: the leader's return one session later than the pair's lag": (
        "earlier = history[len(history) - sessions - lag : -lag, leader]",
        "earlier = history[len(history) - sessions - lag + 1 : -lag + 1, leader]",
    ),
    "both: the session's own return instead of close to close": (
        "traded = (1.0 + month.overnight) * (1.0 + month.intraday) - 1.0",
        "traded = month.intraday",
    ),
    "delayed: the formation's sign ignored": (
        "signal = np.sign(pair.correlation) * earlier / book.vol[leader]",
        "signal = earlier / book.vol[leader]",
    ),
    "delayed: the leader's volatility not divided out": (
        "signal = np.sign(pair.correlation) * earlier / book.vol[leader]",
        "signal = np.sign(pair.correlation) * earlier / 1.0",
    ),
    "delayed: the thresholds are inclusive": (
        "np.where(signal > threshold, 1.0, np.where(signal < -threshold, -1.0, 0.0))",
        "np.where(signal >= threshold, 1.0, np.where(signal <= -threshold, -1.0, 0.0))",
    ),
    "delayed: two units a pair": (
        "np.where(signal > threshold, 1.0, np.where(signal < -threshold, -1.0, 0.0))",
        "2.0 * np.where(signal > threshold, 1.0, np.where(signal < -threshold, -1.0, 0.0))",
    ),
    "delayed: the leader traded, not the follower": (
        "rows[:, follower] = np.where(",
        "rows[:, leader] = np.where(",
    ),
    "delayed: realised correlation not taken in the formation's direction": (
        "np.sign(pair.correlation) * _correlation(earlier, history[-sessions:, follower])",
        "_correlation(earlier, history[-sessions:, follower])",
    ),
    "delayed: realised correlation at a lag one session off": (
        "np.sign(pair.correlation) * _correlation(earlier, history[-sessions:, follower])",
        "np.sign(pair.correlation) * _correlation(history[len(history) - sessions - lag - 1 : -lag - 1, leader], history[-sessions:, follower])",
    ),
    "delayed: realised correlation of the leader with itself": (
        "_correlation(earlier, history[-sessions:, follower])",
        "_correlation(earlier, history[-sessions:, leader])",
    ),
    "inverse: the relative return of the session ahead, not the one just closed": (
        "just_closed = over[len(over) - sessions - 1 : -1]",
        "just_closed = over[len(over) - sessions :]",
    ),
    "inverse: the relative return one session further back": (
        "just_closed = over[len(over) - sessions - 1 : -1]",
        "just_closed = over[len(over) - sessions - 2 : -2]",
    ),
    "inverse: the second stock's return less the first's": (
        "over = history[:, first] / book.vol[first] - history[:, second] / book.vol[second]",
        "over = history[:, second] / book.vol[second] - history[:, first] / book.vol[first]",
    ),
    "inverse: the legs' volatility not divided out": (
        "over = history[:, first] / book.vol[first] - history[:, second] / book.vol[second]",
        "over = history[:, first] - history[:, second]",
    ),
    "inverse: reversal trades the wrong way round": (
        'way = -1.0 if chosen == "reversal" else 1.0',
        'way = 1.0 if chosen == "reversal" else -1.0',
    ),
    "inverse: a negative autocorrelation read as continuation": (
        'chosen = "reversal" if autocorrelation < 0 else "continuation"',
        'chosen = "continuation" if autocorrelation < 0 else "reversal"',
    ),
    "inverse: the window's autocorrelation taken at lag 2": (
        "autocorrelation = _correlation(in_window[:-1], in_window[1:])",
        "autocorrelation = _correlation(in_window[:-2], in_window[2:])",
    ),
    "inverse: the next month's autocorrelation read instead of the window's": (
        "autocorrelation = _correlation(in_window[:-1], in_window[1:])",
        "autocorrelation = _correlation(over[-(sessions + 1) : -1], over[-sessions:])",
    ),
    "inverse: the thresholds are inclusive": (
        "signal = np.where(np.abs(just_closed) > threshold, np.sign(just_closed), 0.0)",
        "signal = np.where(np.abs(just_closed) >= threshold, np.sign(just_closed), 0.0)",
    ),
    "inverse: one leg only": (
        "rows[:, second] = -way * signal",
        "rows[:, second] = 0.0",
    ),
    "inverse: realised correlation not counted in the formation's direction": (
        'extra["realised"].append(np.sign(pair.correlation) * _correlation(history[-sessions:, first], history[-sessions:, second]))',
        'extra["realised"].append(_correlation(history[-sessions:, first], history[-sessions:, second]))',
    ),
    "inverse: the next month's autocorrelation taken at lag 2": (
        'extra["realised_autocorrelation"].append(_correlation(through[:-1], through[1:]))',
        'extra["realised_autocorrelation"].append(_correlation(through[:-2], through[2:]))',
    ),
}

ONLY = (  # the tests built by hand: they pin every rule below in under a second each
    "test_a_follower_is_traded_on_the_leader_s_return_lag_sessions_earlier",
    "test_an_inverse_pair_is_traded_on_the_relative_return_of_the_session_just_closed",
    "test_each_leg_of_an_inverse_pair_is_measured_in_its_own_formation_volatility",
)

if __name__ == "__main__":
    sys.exit(1 if _runner.check(test_strategies, "strategies", BREAKS, PATH, "inverted_finder", only=ONLY) else 0)
