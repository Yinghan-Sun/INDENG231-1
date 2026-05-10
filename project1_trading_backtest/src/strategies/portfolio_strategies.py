from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..portfolio import EqualWeightPortfolioConstructor, InverseVolPortfolioConstructor, PortfolioConstructor
from ..strategy_base import StrategyBase


def _latest_sma(price_history: pd.DataFrame, window: int) -> pd.Series:
    return price_history.tail(window).mean(axis=0)


def _latest_trailing_return(price_history: pd.DataFrame, lookback: int) -> pd.Series:
    if len(price_history) <= lookback:
        return pd.Series(np.nan, index=price_history.columns)
    return price_history.iloc[-1] / price_history.iloc[-lookback - 1] - 1.0


def _latest_vol(price_history: pd.DataFrame, window: int) -> pd.Series:
    returns = price_history.pct_change(fill_method=None)
    return returns.tail(window).std(ddof=1)


def _tradable_mask_from_arrays(current_price: np.ndarray) -> np.ndarray:
    return np.isfinite(current_price) & (current_price > 0)


def _market_proxy_from_prices(prices: pd.DataFrame) -> pd.Series:
    universe_returns = prices.pct_change(fill_method=None).mean(axis=1, skipna=True).fillna(0.0)
    return (1.0 + universe_returns).cumprod()


def _market_regime_ok(market_proxy: float, market_trend_sma: float) -> bool:
    return bool(np.isfinite(market_proxy) and np.isfinite(market_trend_sma) and market_proxy > market_trend_sma)


def _gross_exposure_from_regime(
    breadth: float,
    breadth_threshold: float,
    weak_regime_exposure_cap: float,
    max_gross_exposure: float = 1.0,
    strong_regime_buffer: float = 0.15,
) -> float:
    if breadth < breadth_threshold:
        return 0.0

    if breadth < breadth_threshold + strong_regime_buffer:
        scaled = weak_regime_exposure_cap * (breadth - breadth_threshold) / max(1e-12, strong_regime_buffer)
        return float(np.clip(scaled, 0.0, max_gross_exposure))

    extra = (breadth - (breadth_threshold + strong_regime_buffer)) / max(
        1e-12, 1.0 - (breadth_threshold + strong_regime_buffer)
    )
    gross_exposure = weak_regime_exposure_cap + (max_gross_exposure - weak_regime_exposure_cap) * extra
    return float(np.clip(gross_exposure, 0.0, max_gross_exposure))


def trend_vol_filter_selection_from_arrays(
    *,
    current_price: np.ndarray,
    trend_sma: np.ndarray,
    market_proxy: float,
    market_trend_sma: float,
    fast_return: np.ndarray,
    slow_return: np.ndarray,
    vol: np.ndarray,
    top_k: int,
    breadth_threshold: float,
    vol_quantile: float,
    weak_regime_exposure_cap: float,
) -> Tuple[np.ndarray, float, float]:
    tradable = _tradable_mask_from_arrays(current_price)
    if not np.any(tradable):
        return np.array([], dtype=int), 0.0, 0.0

    trend_mask = tradable & np.isfinite(trend_sma) & (current_price > trend_sma)
    breadth = float(trend_mask.sum() / tradable.sum())
    if breadth < breadth_threshold or not _market_regime_ok(market_proxy, market_trend_sma):
        return np.array([], dtype=int), 0.0, breadth

    score = 0.4 * fast_return + 0.6 * slow_return
    valid_vol = vol[trend_mask & np.isfinite(vol) & (vol > 0)]
    if valid_vol.size == 0:
        return np.array([], dtype=int), 0.0, breadth

    vol_cutoff = float(np.nanquantile(valid_vol, vol_quantile))
    eligible = (
        trend_mask
        & np.isfinite(score)
        & (score > 0)
        & np.isfinite(fast_return)
        & np.isfinite(slow_return)
        & (fast_return > 0)
        & (slow_return > 0)
        & np.isfinite(vol)
        & (vol > 0)
        & (vol <= vol_cutoff)
    )
    selected_idx = np.flatnonzero(eligible)
    if selected_idx.size == 0:
        return np.array([], dtype=int), 0.0, breadth

    rank_score = score[selected_idx] / vol[selected_idx]
    ranked = selected_idx[np.argsort(-rank_score)]
    selected_idx = ranked[:top_k]

    gross_exposure = _gross_exposure_from_regime(
        breadth=breadth,
        breadth_threshold=breadth_threshold,
        weak_regime_exposure_cap=weak_regime_exposure_cap,
    )
    min_positions_for_full_exposure = max(1, min(top_k, 4))
    gross_exposure *= min(1.0, selected_idx.size / min_positions_for_full_exposure)
    return selected_idx.astype(int), gross_exposure, breadth


def cs_momentum_risk_control_selection_from_arrays(
    *,
    current_price: np.ndarray,
    trend_sma: np.ndarray,
    market_proxy: float,
    market_trend_sma: float,
    fast_return: np.ndarray,
    slow_return: np.ndarray,
    vol: np.ndarray,
    top_k: int,
    breadth_threshold: float,
    weak_regime_exposure_cap: float,
) -> Tuple[np.ndarray, float, float]:
    tradable = _tradable_mask_from_arrays(current_price)
    if not np.any(tradable):
        return np.array([], dtype=int), 0.0, 0.0

    trend_mask = tradable & np.isfinite(trend_sma) & (current_price > trend_sma)
    breadth = float(trend_mask.sum() / tradable.sum())
    if breadth < breadth_threshold or not _market_regime_ok(market_proxy, market_trend_sma):
        return np.array([], dtype=int), 0.0, breadth

    with np.errstate(divide="ignore", invalid="ignore"):
        risk_adjusted_score = (0.35 * fast_return + 0.65 * slow_return) / vol
    eligible = (
        trend_mask
        & np.isfinite(risk_adjusted_score)
        & np.isfinite(vol)
        & (vol > 0)
        & np.isfinite(fast_return)
        & np.isfinite(slow_return)
        & (fast_return > 0)
        & (slow_return > 0)
    )
    selected_idx = np.flatnonzero(eligible)
    if selected_idx.size == 0:
        return np.array([], dtype=int), 0.0, breadth

    ranked = selected_idx[np.argsort(-risk_adjusted_score[selected_idx])]
    selected_idx = ranked[:top_k]

    gross_exposure = _gross_exposure_from_regime(
        breadth=breadth,
        breadth_threshold=breadth_threshold,
        weak_regime_exposure_cap=weak_regime_exposure_cap,
    )
    min_positions_for_full_exposure = max(1, min(top_k, 4))
    gross_exposure *= min(1.0, selected_idx.size / min_positions_for_full_exposure)
    return selected_idx.astype(int), gross_exposure, breadth


class BenchmarkSMACrossoverStrategy(StrategyBase):
    def __init__(
        self,
        short_window: int = 20,
        long_window: int = 50,
        constructor: PortfolioConstructor | None = None,
        name: str | None = None,
    ) -> None:
        self.short_window = short_window
        self.long_window = long_window
        self.constructor = constructor or EqualWeightPortfolioConstructor()
        strategy_name = name or f"benchmark1_sma_{self.constructor.name}"
        super().__init__(
            name=strategy_name,
            min_history=long_window,
            params={
                "short_window": short_window,
                "long_window": long_window,
                "portfolio_constructor": self.constructor.name,
            },
            description="Benchmark 1: select stocks with short SMA above long SMA.",
        )

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        short_sma = _latest_sma(price_history, self.short_window)
        long_sma = _latest_sma(price_history, self.long_window)
        selected = short_sma.index[(short_sma > long_sma) & short_sma.notna() & long_sma.notna()].tolist()
        return self.constructor.construct_weights(selected, price_history)


class BenchmarkTopKMomentumStrategy(StrategyBase):
    def __init__(
        self,
        lookback: int = 30,
        top_k: int = 10,
        constructor: PortfolioConstructor | None = None,
        name: str | None = None,
    ) -> None:
        self.lookback = lookback
        self.top_k = top_k
        self.constructor = constructor or EqualWeightPortfolioConstructor()
        strategy_name = name or f"benchmark2_topk_{self.constructor.name}"
        super().__init__(
            name=strategy_name,
            min_history=lookback + 1,
            params={"lookback": lookback, "top_k": top_k, "portfolio_constructor": self.constructor.name},
            description="Benchmark 2: select top-K trailing return stocks.",
        )

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        signal = _latest_trailing_return(price_history, self.lookback).dropna()
        selected = signal.sort_values(ascending=False).head(self.top_k).index.tolist()
        return self.constructor.construct_weights(selected, price_history)


class _PreparedSignalStrategy(StrategyBase):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._columns: pd.Index | None = None
        self._date_to_position: Dict[pd.Timestamp, int] = {}
        self._current_prices: np.ndarray | None = None
        self._fast_return: np.ndarray | None = None
        self._slow_return: np.ndarray | None = None
        self._trend_sma: np.ndarray | None = None
        self._vol: np.ndarray | None = None
        self._market_proxy: np.ndarray | None = None
        self._market_trend_sma: np.ndarray | None = None

    def _prepare_common_signals(
        self,
        prices: pd.DataFrame,
        *,
        fast_lookback: int,
        slow_lookback: int,
        trend_window: int,
        vol_window: int,
    ) -> None:
        self._columns = prices.columns
        self._date_to_position = {date: idx for idx, date in enumerate(prices.index)}
        self._current_prices = prices.to_numpy(dtype=float)
        self._fast_return = (prices / prices.shift(fast_lookback) - 1.0).to_numpy(dtype=float)
        self._slow_return = (prices / prices.shift(slow_lookback) - 1.0).to_numpy(dtype=float)
        self._trend_sma = prices.rolling(trend_window, min_periods=trend_window).mean().to_numpy(dtype=float)
        returns = prices.pct_change(fill_method=None)
        self._vol = returns.rolling(vol_window, min_periods=vol_window).std(ddof=1).to_numpy(dtype=float)
        market_proxy = _market_proxy_from_prices(prices)
        self._market_proxy = market_proxy.to_numpy(dtype=float)
        self._market_trend_sma = market_proxy.rolling(trend_window, min_periods=trend_window).mean().to_numpy(dtype=float)

    def _prepared_rows(self, current_date: pd.Timestamp) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._columns is None or self._current_prices is None or self._trend_sma is None:
            raise RuntimeError("Strategy signals have not been prepared.")

        position = self._date_to_position[current_date]
        return (
            self._current_prices[position],
            self._fast_return[position],
            self._slow_return[position],
            self._trend_sma[position],
        )

    def _vol_row(self, current_date: pd.Timestamp) -> np.ndarray:
        if self._vol is None:
            raise RuntimeError("Strategy volatility cache has not been prepared.")
        return self._vol[self._date_to_position[current_date]]

    def _market_regime_row(self, current_date: pd.Timestamp) -> Tuple[float, float]:
        if self._market_proxy is None or self._market_trend_sma is None:
            raise RuntimeError("Strategy market regime cache has not been prepared.")
        position = self._date_to_position[current_date]
        return float(self._market_proxy[position]), float(self._market_trend_sma[position])

    def _weights_from_selected_assets(
        self,
        selected_idx: np.ndarray,
        gross_exposure: float,
        price_history: pd.DataFrame,
        constructor: PortfolioConstructor,
    ) -> pd.Series:
        if self._columns is None or selected_idx.size == 0 or gross_exposure <= 0.0:
            return self.empty_weights(price_history.columns)

        selected_assets = self._columns.take(selected_idx).tolist()
        base_weights = constructor.construct_weights(selected_assets, price_history)
        return base_weights * gross_exposure

    def finalize_backtest(self) -> None:
        self._columns = None
        self._date_to_position = {}
        self._current_prices = None
        self._fast_return = None
        self._slow_return = None
        self._trend_sma = None
        self._vol = None
        self._market_proxy = None
        self._market_trend_sma = None


class TrendVolFilterStrategy(_PreparedSignalStrategy):
    def __init__(
        self,
        lookback_fast: int = 20,
        lookback_slow: int = 90,
        top_k: int = 5,
        trend_window: int = 150,
        vol_window: int = 20,
        vol_quantile: float = 0.8,
        breadth_threshold: float = 0.5,
        weak_regime_exposure_cap: float = 0.5,
        max_position_cap: float = 0.15,
        constructor: PortfolioConstructor | None = None,
        name: str = "new_strategy_trend_vol_filter",
    ) -> None:
        self.lookback_fast = lookback_fast
        self.lookback_slow = lookback_slow
        self.top_k = top_k
        self.trend_window = trend_window
        self.vol_window = vol_window
        self.vol_quantile = vol_quantile
        self.breadth_threshold = breadth_threshold
        self.weak_regime_exposure_cap = weak_regime_exposure_cap
        self.max_position_cap = max_position_cap
        self.constructor = constructor or InverseVolPortfolioConstructor(vol_window=vol_window)
        super().__init__(
            name=name,
            min_history=max(lookback_slow + 1, trend_window, vol_window + 1),
            params={
                "lookback_fast": lookback_fast,
                "lookback_slow": lookback_slow,
                "top_k": top_k,
                "trend_window": trend_window,
                "vol_window": vol_window,
                "vol_quantile": vol_quantile,
                "breadth_threshold": breadth_threshold,
                "weak_regime_exposure_cap": weak_regime_exposure_cap,
                "max_position_cap": max_position_cap,
                "portfolio_constructor": self.constructor.name,
            },
            description=(
                "New strategy 1: dual-horizon momentum with long-trend and market-regime filters, "
                "plus a cross-sectional volatility screen, inverse-volatility sizing, a position cap, "
                "and defensive cash in weak regimes."
            ),
            max_weight_per_asset=max_position_cap,
        )

    def prepare_backtest(self, prices: pd.DataFrame) -> None:
        self._prepare_common_signals(
            prices,
            fast_lookback=self.lookback_fast,
            slow_lookback=self.lookback_slow,
            trend_window=self.trend_window,
            vol_window=self.vol_window,
        )

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        current_date = price_history.index[-1]
        current_price, fast_return, slow_return, trend_sma = self._prepared_rows(current_date)
        market_proxy, market_trend_sma = self._market_regime_row(current_date)
        vol = self._vol_row(current_date)
        selected_idx, gross_exposure, _ = trend_vol_filter_selection_from_arrays(
            current_price=current_price,
            trend_sma=trend_sma,
            market_proxy=market_proxy,
            market_trend_sma=market_trend_sma,
            fast_return=fast_return,
            slow_return=slow_return,
            vol=vol,
            top_k=self.top_k,
            breadth_threshold=self.breadth_threshold,
            vol_quantile=self.vol_quantile,
            weak_regime_exposure_cap=self.weak_regime_exposure_cap,
        )
        return self._weights_from_selected_assets(
            selected_idx=selected_idx,
            gross_exposure=gross_exposure,
            price_history=price_history,
            constructor=self.constructor,
        )


class CrossSectionalMomentumRiskControlStrategy(_PreparedSignalStrategy):
    def __init__(
        self,
        lookback_fast: int = 20,
        lookback_slow: int = 90,
        top_k: int = 5,
        vol_window: int = 20,
        trend_window: int = 100,
        breadth_threshold: float = 0.5,
        weak_regime_exposure_cap: float = 0.5,
        max_position_cap: float = 0.15,
        constructor: PortfolioConstructor | None = None,
        name: str = "new_strategy_cs_momentum_risk_control",
    ) -> None:
        self.lookback_fast = lookback_fast
        self.lookback_slow = lookback_slow
        self.top_k = top_k
        self.vol_window = vol_window
        self.trend_window = trend_window
        self.breadth_threshold = breadth_threshold
        self.weak_regime_exposure_cap = weak_regime_exposure_cap
        self.max_position_cap = max_position_cap
        self.constructor = constructor or InverseVolPortfolioConstructor(vol_window=vol_window)
        super().__init__(
            name=name,
            min_history=max(lookback_slow + 1, vol_window + 1, trend_window),
            params={
                "lookback_fast": lookback_fast,
                "lookback_slow": lookback_slow,
                "top_k": top_k,
                "vol_window": vol_window,
                "trend_window": trend_window,
                "breadth_threshold": breadth_threshold,
                "weak_regime_exposure_cap": weak_regime_exposure_cap,
                "max_position_cap": max_position_cap,
                "portfolio_constructor": self.constructor.name,
            },
            description=(
                "New strategy 2: risk-adjusted dual-horizon cross-sectional momentum with long-trend "
                "and market-regime filters, inverse-volatility sizing, a position cap, and defensive cash."
            ),
            max_weight_per_asset=max_position_cap,
        )

    def prepare_backtest(self, prices: pd.DataFrame) -> None:
        self._prepare_common_signals(
            prices,
            fast_lookback=self.lookback_fast,
            slow_lookback=self.lookback_slow,
            trend_window=self.trend_window,
            vol_window=self.vol_window,
        )

    def generate_target_weights(self, price_history: pd.DataFrame) -> pd.Series:
        self.validate_history(price_history, self.min_history)
        current_date = price_history.index[-1]
        current_price, fast_return, slow_return, trend_sma = self._prepared_rows(current_date)
        market_proxy, market_trend_sma = self._market_regime_row(current_date)
        vol = self._vol_row(current_date)
        selected_idx, gross_exposure, _ = cs_momentum_risk_control_selection_from_arrays(
            current_price=current_price,
            trend_sma=trend_sma,
            market_proxy=market_proxy,
            market_trend_sma=market_trend_sma,
            fast_return=fast_return,
            slow_return=slow_return,
            vol=vol,
            top_k=self.top_k,
            breadth_threshold=self.breadth_threshold,
            weak_regime_exposure_cap=self.weak_regime_exposure_cap,
        )
        return self._weights_from_selected_assets(
            selected_idx=selected_idx,
            gross_exposure=gross_exposure,
            price_history=price_history,
            constructor=self.constructor,
        )
