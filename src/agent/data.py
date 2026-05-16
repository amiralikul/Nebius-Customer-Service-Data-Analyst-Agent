"""Loads and exposes the Bitext Customer Service dataset."""

from pathlib import Path

import pandas as pd

_CSV_PATH = Path(__file__).parent / "data" / "bitext_customer_support.csv"

df: pd.DataFrame = pd.read_csv(_CSV_PATH)
