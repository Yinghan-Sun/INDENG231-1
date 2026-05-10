from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd


@dataclass
class StrategyBase(ABC):
    """
    Base class for all strategies.

    Each strategy receives a price history DataFrame with rows up to and including
    the current trading date, and must output a target weight vector indexed by
    the same asset universe.
    """

    name: str
    min_history: int = 1
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    max_weight_per_asset: float = 1.0

    @abstractmethod
    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        """Return target weights indexed by ticker using only price_history up to today."""

    def prepare_backtest(self, prices: pd.DataFrame) -> None:
        """Optional hook for signal precomputation before the backtest loop starts."""

    def finalize_backtest(self) -> None:
        """Optional hook for releasing cached state after a backtest run."""

    def get_config(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "min_history": self.min_history,
            "description": self.description,
            "params": self.params,
            "max_weight_per_asset": self.max_weight_per_asset,
        }

    @staticmethod
    def empty_weights(columns: pd.Index) -> pd.Series:
        return pd.Series(0.0, index=columns, dtype=float)

    @staticmethod
    def validate_history(price_history: pd.DataFrame, min_history: int) -> None:
        if len(price_history) < min_history:
            raise ValueError(
                f"Not enough history for strategy. Need {min_history}, got {len(price_history)}."
            )


@dataclass
class BacktestResult:
    strategy_name: str
    nav: pd.Series
    daily_returns: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    metrics: Dict[str, float]
    config: Dict[str, Any]
    daily_details: Optional[pd.DataFrame] = None
