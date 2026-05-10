from __future__ import annotations

import numpy as np
import pandas as pd

from ..strategy_base import StrategyBase


def _trailing_return(series: pd.Series, lookback: int) -> float:
    if len(series) <= lookback:
        return np.nan
    return float(series.iloc[-1] / series.iloc[-lookback - 1] - 1.0)


class SingleStockMomentumStrategy(StrategyBase):
    def __init__(self, ticker: str, lookback: int = 20, threshold: float = 0.0) -> None:
        super().__init__(
            name=f"single_momentum_{ticker}",
            min_history=lookback + 1,
            params={"ticker": ticker, "lookback": lookback, "threshold": threshold},
            description="Long the single stock when trailing return is positive enough.",
        )
        self.ticker = ticker.upper()
        self.lookback = lookback
        self.threshold = threshold

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        weights = self.empty_weights(price_history.columns)
        series = price_history[self.ticker].dropna()
        signal = _trailing_return(series, self.lookback)
        if np.isfinite(signal) and signal > self.threshold:
            weights.loc[self.ticker] = 1.0
        return weights


class SingleStockMeanReversionStrategy(StrategyBase):
    def __init__(self, ticker: str, lookback: int = 5, threshold: float = -0.03) -> None:
        super().__init__(
            name=f"single_mean_reversion_{ticker}",
            min_history=lookback + 1,
            params={"ticker": ticker, "lookback": lookback, "threshold": threshold},
            description="Long the stock after a sufficiently negative short-term return.",
        )
        self.ticker = ticker.upper()
        self.lookback = lookback
        self.threshold = threshold

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        weights = self.empty_weights(price_history.columns)
        series = price_history[self.ticker].dropna()
        signal = _trailing_return(series, self.lookback)
        if np.isfinite(signal) and signal < self.threshold:
            weights.loc[self.ticker] = 1.0
        return weights


class SingleStockSMACrossoverStrategy(StrategyBase):
    def __init__(self, ticker: str, short_window: int = 20, long_window: int = 50) -> None:
        super().__init__(
            name=f"single_sma_crossover_{ticker}",
            min_history=long_window,
            params={"ticker": ticker, "short_window": short_window, "long_window": long_window},
            description="Long the stock when short SMA is above long SMA.",
        )
        self.ticker = ticker.upper()
        self.short_window = short_window
        self.long_window = long_window

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        weights = self.empty_weights(price_history.columns)
        series = price_history[self.ticker].dropna()
        short_ma = series.tail(self.short_window).mean()
        long_ma = series.tail(self.long_window).mean()
        if np.isfinite(short_ma) and np.isfinite(long_ma) and short_ma > long_ma:
            weights.loc[self.ticker] = 1.0
        return weights


class SingleStockBollingerReversionStrategy(StrategyBase):
    def __init__(self, ticker: str, window: int = 20, num_std: float = 2.0) -> None:
        super().__init__(
            name=f"single_bollinger_reversion_{ticker}",
            min_history=window,
            params={"ticker": ticker, "window": window, "num_std": num_std},
            description="Long the stock when price falls below the lower Bollinger band.",
        )
        self.ticker = ticker.upper()
        self.window = window
        self.num_std = num_std

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        weights = self.empty_weights(price_history.columns)
        series = price_history[self.ticker].dropna()
        recent = series.tail(self.window)
        mean = recent.mean()
        std = recent.std(ddof=1)
        lower_band = mean - self.num_std * std
        if np.isfinite(lower_band) and series.iloc[-1] < lower_band:
            weights.loc[self.ticker] = 1.0
        return weights


class SingleStockBreakoutStrategy(StrategyBase):
    def __init__(self, ticker: str, lookback: int = 20) -> None:
        super().__init__(
            name=f"single_breakout_{ticker}",
            min_history=lookback + 1,
            params={"ticker": ticker, "lookback": lookback},
            description="Long the stock when today's close breaks above the prior lookback high.",
        )
        self.ticker = ticker.upper()
        self.lookback = lookback

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        weights = self.empty_weights(price_history.columns)
        series = price_history[self.ticker].dropna()
        prior_high = series.iloc[-self.lookback - 1 : -1].max()
        if np.isfinite(prior_high) and series.iloc[-1] > prior_high:
            weights.loc[self.ticker] = 1.0
        return weights
