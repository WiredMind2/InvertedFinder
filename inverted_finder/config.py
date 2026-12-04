"""Project paths and endpoint constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

MODES = ("inverse", "lagged")

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP500_CACHE = DATA_DIR / "sp500.csv"
SP500_SNAPSHOT = PROJECT_ROOT / "universe" / "sp500.txt"

USER_AGENT = "InvertedFinder/0.1 (+https://github.com/WiredMind2/InvertedFinder)"
