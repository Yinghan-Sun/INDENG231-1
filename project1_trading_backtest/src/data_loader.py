from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .utils import (
    DATE_COLUMN_CANDIDATES,
    PRICE_COLUMN_CANDIDATES,
    TICKER_COLUMN_CANDIDATES,
    normalize_column_name,
)


class DataLoader:
    def __init__(
        self,
        file_path: str,
        date_col: Optional[str] = None,
        ticker_col: Optional[str] = None,
        price_col: Optional[str] = None,
    ) -> None:
        self.file_path = Path(file_path)
        self.date_col = date_col
        self.ticker_col = ticker_col
        self.price_col = price_col

    def load_prices(self) -> pd.DataFrame:
        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Data file not found: {self.file_path}. Put the dataset in data/ or pass --data."
            )

        df = pd.read_csv(self.file_path)
        if df.empty:
            raise ValueError("Loaded CSV is empty.")

        original_columns = list(df.columns)
        normalized_columns = [normalize_column_name(c) for c in df.columns]
        rename_map = {old: new for old, new in zip(original_columns, normalized_columns)}
        df = df.rename(columns=rename_map)

        if self._looks_like_long_format(df):
            prices = self._load_long_format(df)
        else:
            prices = self._load_wide_format(df)

        prices = prices.sort_index()
        prices = prices[~prices.index.duplicated(keep="last")]
        prices = prices.apply(pd.to_numeric, errors="coerce")
        prices = prices.replace([np.inf, -np.inf], np.nan)
        prices = prices.ffill()
        prices = prices.dropna(axis=1, how="all")
        prices = prices.loc[:, prices.nunique(dropna=True) > 1]

        if prices.empty:
            raise ValueError("No usable price matrix could be constructed from the CSV.")

        prices.columns = [str(c).upper() for c in prices.columns]
        return prices

    def compute_returns(self, prices: pd.DataFrame) -> pd.DataFrame:
        returns = prices.pct_change(fill_method=None)
        returns = returns.replace([np.inf, -np.inf], np.nan)
        return returns

    def _looks_like_long_format(self, df: pd.DataFrame) -> bool:
        cols = set(df.columns)
        date_col = self.date_col or self._find_first_match(cols, DATE_COLUMN_CANDIDATES)
        ticker_col = self.ticker_col or self._find_first_match(cols, TICKER_COLUMN_CANDIDATES)
        price_col = self.price_col or self._find_first_match(cols, PRICE_COLUMN_CANDIDATES)
        return date_col is not None and ticker_col is not None and price_col is not None

    def _load_long_format(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = set(df.columns)
        date_col = self.date_col or self._find_first_match(cols, DATE_COLUMN_CANDIDATES)
        ticker_col = self.ticker_col or self._find_first_match(cols, TICKER_COLUMN_CANDIDATES)
        price_col = self.price_col or self._find_first_match(cols, PRICE_COLUMN_CANDIDATES)

        if not (date_col and ticker_col and price_col):
            raise ValueError("Unable to infer date/ticker/price columns for long-format CSV.")

        tmp = df[[date_col, ticker_col, price_col]].copy()
        tmp[date_col] = pd.to_datetime(tmp[date_col])
        tmp[ticker_col] = tmp[ticker_col].astype(str).str.upper().str.strip()
        tmp[price_col] = pd.to_numeric(tmp[price_col], errors="coerce")
        prices = tmp.pivot_table(index=date_col, columns=ticker_col, values=price_col, aggfunc="last")
        prices.index.name = "Date"
        return prices

    def _load_wide_format(self, df: pd.DataFrame) -> pd.DataFrame:
        date_col = self.date_col
        if date_col is None:
            for col in df.columns:
                if normalize_column_name(col) in DATE_COLUMN_CANDIDATES:
                    date_col = col
                    break
            if date_col is None:
                date_col = df.columns[0]

        tmp = df.copy()
        tmp[date_col] = pd.to_datetime(tmp[date_col])
        tmp = tmp.set_index(date_col)
        tmp.index.name = "Date"
        return tmp

    @staticmethod
    def _find_first_match(columns: set[str], candidates: list[str]) -> Optional[str]:
        for candidate in candidates:
            normalized = normalize_column_name(candidate)
            if normalized in columns:
                return normalized
        return None
