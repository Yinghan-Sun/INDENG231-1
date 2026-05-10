from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .utils import normalize_weights


@dataclass
class PortfolioConstructor(ABC):
    name: str

    @abstractmethod
    def construct_weights(
        self,
        selected_assets: Sequence[str],
        price_history: pd.DataFrame,
    ) -> pd.Series:
        """Construct a target weight vector using only historical data up to today."""


@dataclass
class EqualWeightPortfolioConstructor(PortfolioConstructor):
    name: str = "equal_weight"

    def construct_weights(
        self,
        selected_assets: Sequence[str],
        price_history: pd.DataFrame,
    ) -> pd.Series:
        weights = pd.Series(0.0, index=price_history.columns, dtype=float)
        selected = [asset for asset in selected_assets if asset in weights.index]
        if len(selected) == 0:
            return weights
        weights.loc[selected] = 1.0 / len(selected)
        return weights


@dataclass
class InverseVolPortfolioConstructor(PortfolioConstructor):
    vol_window: int = 20
    name: str = "inverse_vol"

    def construct_weights(
        self,
        selected_assets: Sequence[str],
        price_history: pd.DataFrame,
    ) -> pd.Series:
        weights = pd.Series(0.0, index=price_history.columns, dtype=float)
        selected = [asset for asset in selected_assets if asset in weights.index]
        if len(selected) == 0:
            return weights

        rets = price_history[selected].pct_change(fill_method=None)
        vol = rets.tail(self.vol_window).std(ddof=1)
        vol = vol.replace(0.0, np.nan)
        inv_vol = 1.0 / vol
        inv_vol = inv_vol.replace([np.inf, -np.inf], np.nan).dropna()

        if inv_vol.empty:
            return weights

        weights.loc[inv_vol.index] = inv_vol / inv_vol.sum()
        return normalize_weights(weights, weights.index)
