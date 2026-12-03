"""Seeded synthetic price data for tests: no network, fully reproducible."""

import numpy as np
import pandas as pd


def gbm_returns(seed: int, n: int, vol: float = 0.01) -> np.ndarray:
    """Geometric-Brownian daily returns from a seeded generator."""
    return np.random.default_rng(seed).normal(0.0, vol, n)


def prices_from_returns(returns, start: float = 100.0) -> np.ndarray:
    """One price per return, preceded by the starting price."""
    return np.concatenate([[start], start * np.cumprod(1.0 + np.asarray(returns))])


def make_closes(series: dict, start: str = "2025-01-02") -> pd.DataFrame:
    """Closes on business days from per-ticker return arrays of equal length."""
    prices = {t: prices_from_returns(r) for t, r in series.items()}
    index = pd.bdate_range(start, periods=len(next(iter(prices.values()))))
    return pd.DataFrame(prices, index=index)
