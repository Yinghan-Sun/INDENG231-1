from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .utils import annualization_factor, safe_divide


@dataclass
class PerformanceEvaluator:
    freq: str = "daily"
    risk_free_rate: float = 0.0

    def evaluate(self, daily_returns: pd.Series, nav: pd.Series) -> Dict[str, float]:
        daily_returns = daily_returns.dropna().astype(float)
        nav = nav.dropna().astype(float)
        ann = annualization_factor(self.freq)

        if len(daily_returns) == 0 or len(nav) < 2:
            return {
                "cumulative_return": 0.0,
                "annualized_return": 0.0,
                "annualized_volatility": 0.0,
                "sharpe_ratio": 0.0,
                "maximum_drawdown": 0.0,
                "win_rate": 0.0,
                "num_days": float(len(daily_returns)),
            }

        cumulative_return = float(nav.iloc[-1] / nav.iloc[0] - 1.0)
        n = len(daily_returns)
        annualized_return = float((1.0 + cumulative_return) ** (ann / max(n, 1)) - 1.0)
        annualized_volatility = float(daily_returns.std(ddof=1) * np.sqrt(ann)) if n > 1 else 0.0

        excess_daily = daily_returns - self.risk_free_rate / ann
        sharpe_ratio = float(
            safe_divide(excess_daily.mean() * np.sqrt(ann), excess_daily.std(ddof=1), default=0.0)
        ) if n > 1 else 0.0

        running_max = nav.cummax()
        drawdown = nav / running_max - 1.0
        max_drawdown = float(drawdown.min())
        win_rate = float((daily_returns > 0).mean())

        return {
            "cumulative_return": cumulative_return,
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "sharpe_ratio": sharpe_ratio,
            "maximum_drawdown": max_drawdown,
            "win_rate": win_rate,
            "num_days": float(n),
        }
