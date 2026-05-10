from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Callable, Dict, Iterable, List

import numpy as np
import pandas as pd

from .metrics import PerformanceEvaluator
from .strategies.portfolio_strategies import (
    cs_momentum_risk_control_selection_from_arrays,
    trend_vol_filter_selection_from_arrays,
)
from .utils import ensure_dir, write_json


SelectionFunction = Callable[..., tuple[np.ndarray, float, float]]


@dataclass
class SearchCache:
    dates: pd.Index
    returns: np.ndarray
    current_prices: np.ndarray
    market_proxy: np.ndarray
    trailing_returns: Dict[int, np.ndarray]
    trend_sma: Dict[int, np.ndarray]
    market_trend_sma: Dict[int, np.ndarray]
    rolling_vol: Dict[int, np.ndarray]


def _expand_grid(grid_config: Dict[str, Iterable[float | int]]) -> List[Dict[str, float | int]]:
    keys = list(grid_config.keys())
    values = [list(grid_config[key]) for key in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def _build_search_cache(
    prices: pd.DataFrame,
    *,
    lookbacks: Iterable[int],
    trend_windows: Iterable[int],
    vol_windows: Iterable[int],
) -> SearchCache:
    lookback_list = sorted(set(int(v) for v in lookbacks))
    trend_window_list = sorted(set(int(v) for v in trend_windows))
    vol_window_list = sorted(set(int(v) for v in vol_windows))

    returns = prices.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    current_prices = prices.to_numpy(dtype=float)
    universe_returns = prices.pct_change(fill_method=None).mean(axis=1, skipna=True).fillna(0.0)
    market_proxy = (1.0 + universe_returns).cumprod()
    trailing_returns = {
        lookback: (prices / prices.shift(lookback) - 1.0).to_numpy(dtype=float) for lookback in lookback_list
    }
    trend_sma = {
        window: prices.rolling(window, min_periods=window).mean().to_numpy(dtype=float)
        for window in trend_window_list
    }
    market_trend_sma = {
        window: market_proxy.rolling(window, min_periods=window).mean().to_numpy(dtype=float)
        for window in trend_window_list
    }
    rolling_returns = prices.pct_change(fill_method=None)
    rolling_vol = {
        window: rolling_returns.rolling(window, min_periods=window).std(ddof=1).to_numpy(dtype=float)
        for window in vol_window_list
    }
    return SearchCache(
        dates=prices.index,
        returns=returns,
        current_prices=current_prices,
        market_proxy=market_proxy.to_numpy(dtype=float),
        trailing_returns=trailing_returns,
        trend_sma=trend_sma,
        market_trend_sma=market_trend_sma,
        rolling_vol=rolling_vol,
    )


def _weights_from_inverse_vol(
    *,
    selected_idx: np.ndarray,
    vol_row: np.ndarray,
    gross_exposure: float,
    max_position_cap: float,
    n_assets: int,
) -> np.ndarray:
    weights = np.zeros(n_assets, dtype=float)
    if selected_idx.size == 0 or gross_exposure <= 0.0:
        return weights

    inv_vol = 1.0 / vol_row[selected_idx]
    valid = np.isfinite(inv_vol) & (inv_vol > 0)
    if not np.any(valid):
        return weights

    chosen = selected_idx[valid]
    inv_vol = inv_vol[valid]
    base_weights = gross_exposure * inv_vol / inv_vol.sum()
    weights[chosen] = np.minimum(base_weights, max_position_cap)
    return weights


def _nav_from_daily_returns(daily_returns: pd.Series) -> pd.Series:
    if daily_returns.empty:
        return pd.Series(dtype=float, name="nav")

    anchor_loc = daily_returns.index[0] - pd.Timedelta(days=1)
    anchor = pd.Series([1.0], index=pd.Index([anchor_loc], name=daily_returns.index.name), name="nav")
    nav = (1.0 + daily_returns).cumprod().rename("nav")
    return pd.concat([anchor, nav])


def _evaluate_daily_returns(evaluator: PerformanceEvaluator, daily_returns: pd.Series) -> Dict[str, float]:
    if daily_returns.empty:
        return evaluator.evaluate(pd.Series(dtype=float), pd.Series(dtype=float))
    nav = _nav_from_daily_returns(daily_returns)
    return evaluator.evaluate(daily_returns=daily_returns, nav=nav)


def _selection_score(metrics: Dict[str, float]) -> float:
    return float(
        metrics["sharpe_ratio"]
        + 0.15 * metrics["annualized_return"]
        - 0.75 * metrics["annualized_volatility"]
        + 1.50 * metrics["maximum_drawdown"]
    )


def _simulate_strategy(
    *,
    cache: SearchCache,
    params: Dict[str, float | int],
    selection_fn: SelectionFunction,
    min_history: int,
) -> pd.Series:
    n_days, n_assets = cache.current_prices.shape
    start_idx = max(int(min_history), 1)
    weights = np.zeros(n_assets, dtype=float)
    records: List[float] = []
    dates: List[pd.Timestamp] = []

    for t in range(start_idx, n_days):
        records.append(float(np.dot(weights, cache.returns[t])))
        dates.append(cache.dates[t])

        vol_row = cache.rolling_vol[int(params["vol_window"])][t]
        selected_idx, gross_exposure, _ = selection_fn(
            current_price=cache.current_prices[t],
            trend_sma=cache.trend_sma[int(params["trend_window"])][t],
            market_proxy=float(cache.market_proxy[t]),
            market_trend_sma=float(cache.market_trend_sma[int(params["trend_window"])][t]),
            fast_return=cache.trailing_returns[int(params["lookback_fast"])][t],
            slow_return=cache.trailing_returns[int(params["lookback_slow"])][t],
            vol=vol_row,
            top_k=int(params["top_k"]),
            breadth_threshold=float(params["breadth_threshold"]),
            weak_regime_exposure_cap=float(params["weak_regime_exposure_cap"]),
            **({"vol_quantile": float(params["vol_quantile"])} if "vol_quantile" in params else {}),
        )
        weights = _weights_from_inverse_vol(
            selected_idx=selected_idx,
            vol_row=vol_row,
            gross_exposure=gross_exposure,
            max_position_cap=float(params["max_position_cap"]),
            n_assets=n_assets,
        )

    return pd.Series(records, index=pd.Index(dates, name="date"), name="daily_return")


def _evaluate_grid(
    *,
    strategy_name: str,
    grid: List[Dict[str, float | int]],
    cache: SearchCache,
    selection_fn: SelectionFunction,
    min_history_fn: Callable[[Dict[str, float | int]], int],
    train_end_date: pd.Timestamp,
    evaluator: PerformanceEvaluator,
    selection_metric: str,
) -> tuple[pd.DataFrame, Dict[str, float | int]]:
    rows: List[Dict[str, float | int]] = []
    test_start_date = cache.dates[cache.dates.get_loc(train_end_date) + 1]
    test_end_date = cache.dates[-1]

    for params in grid:
        daily_returns = _simulate_strategy(
            cache=cache,
            params=params,
            selection_fn=selection_fn,
            min_history=min_history_fn(params),
        )
        train_returns = daily_returns.loc[daily_returns.index <= train_end_date]
        test_returns = daily_returns.loc[daily_returns.index >= test_start_date]

        full_metrics = _evaluate_daily_returns(evaluator, daily_returns)
        train_metrics = _evaluate_daily_returns(evaluator, train_returns)
        test_metrics = _evaluate_daily_returns(evaluator, test_returns)
        full_metrics["selection_score"] = _selection_score(full_metrics)
        train_metrics["selection_score"] = _selection_score(train_metrics)
        test_metrics["selection_score"] = _selection_score(test_metrics)

        row: Dict[str, float | int] = {
            "strategy_name": strategy_name,
            "train_end_date": str(train_end_date.date()),
            "test_start_date": str(test_start_date.date()),
            "test_end_date": str(test_end_date.date()),
        }
        row.update(params)
        row.update({f"full_{k}": v for k, v in full_metrics.items()})
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"test_{k}": v for k, v in test_metrics.items()})
        rows.append(row)

    results = pd.DataFrame(rows)
    primary_column = "train_selection_score" if selection_metric == "selection_score" else f"train_{selection_metric}"
    sort_columns = [
        primary_column,
        "train_sharpe_ratio",
        "train_maximum_drawdown",
        "train_annualized_volatility",
        "train_annualized_return",
    ]
    ascending = [False, False, False, True, False]
    results = results.sort_values(sort_columns, ascending=ascending).reset_index(drop=True)
    results["selection_rank"] = np.arange(1, len(results) + 1)
    results["selected"] = False
    results.loc[0, "selected"] = True

    selected_columns = [
        column
        for column in results.columns
        if column not in {"strategy_name", "selection_rank", "selected"}
        and not column.startswith("full_")
        and not column.startswith("train_")
        and not column.startswith("test_")
        and not column.endswith("_date")
    ]
    selected_params: Dict[str, float | int] = {}
    for column in selected_columns:
        value = results.loc[0, column]
        if hasattr(value, "item"):
            value = value.item()
        selected_params[column] = value
    return results, selected_params


def tune_custom_strategies(
    *,
    prices: pd.DataFrame,
    search_config: Dict[str, object],
    output_dir: str | Path,
) -> Dict[str, Dict[str, float | int]]:
    output_dir = ensure_dir(output_dir)
    if not search_config.get("enabled", True):
        return {}

    train_fraction = float(search_config.get("train_fraction", 0.6))
    if not 0.4 <= train_fraction < 1.0:
        raise ValueError("custom_strategy_search.train_fraction must be in [0.4, 1.0).")

    train_end_idx = min(max(int(len(prices) * train_fraction) - 1, 1), len(prices) - 2)
    train_end_date = prices.index[train_end_idx]
    evaluator = PerformanceEvaluator()
    selection_metric = str(search_config.get("selection_metric", "selection_score"))

    trend_grid = _expand_grid(search_config["trend_vol_filter"])
    cs_grid = _expand_grid(search_config["cs_momentum_risk_control"])

    lookbacks = []
    trend_windows = []
    vol_windows = []
    for grid in [trend_grid, cs_grid]:
        for params in grid:
            lookbacks.extend([int(params["lookback_fast"]), int(params["lookback_slow"])])
            trend_windows.append(int(params["trend_window"]))
            vol_windows.append(int(params["vol_window"]))

    cache = _build_search_cache(
        prices,
        lookbacks=lookbacks,
        trend_windows=trend_windows,
        vol_windows=vol_windows,
    )

    trend_results, trend_selected = _evaluate_grid(
        strategy_name="new_strategy_trend_vol_filter",
        grid=trend_grid,
        cache=cache,
        selection_fn=trend_vol_filter_selection_from_arrays,
        min_history_fn=lambda params: max(
            int(params["lookback_slow"]) + 1,
            int(params["trend_window"]),
            int(params["vol_window"]) + 1,
        ),
        train_end_date=train_end_date,
        evaluator=evaluator,
        selection_metric=selection_metric,
    )
    trend_results.to_csv(output_dir / "trend_vol_filter_grid_search.csv", index=False)

    cs_results, cs_selected = _evaluate_grid(
        strategy_name="new_strategy_cs_momentum_risk_control",
        grid=cs_grid,
        cache=cache,
        selection_fn=cs_momentum_risk_control_selection_from_arrays,
        min_history_fn=lambda params: max(
            int(params["lookback_slow"]) + 1,
            int(params["trend_window"]),
            int(params["vol_window"]) + 1,
        ),
        train_end_date=train_end_date,
        evaluator=evaluator,
        selection_metric=selection_metric,
    )
    cs_results.to_csv(output_dir / "cs_momentum_risk_control_grid_search.csv", index=False)

    selection_summary = pd.DataFrame(
        [
            {
                "strategy_name": "new_strategy_trend_vol_filter",
                **trend_selected,
                **trend_results.loc[trend_results["selected"]].iloc[0][
                    [
                        "train_sharpe_ratio",
                        "train_selection_score",
                        "test_sharpe_ratio",
                        "test_selection_score",
                        "full_sharpe_ratio",
                        "full_selection_score",
                        "train_annualized_return",
                        "test_annualized_return",
                        "full_annualized_return",
                        "full_annualized_volatility",
                        "full_maximum_drawdown",
                    ]
                ].to_dict(),
            },
            {
                "strategy_name": "new_strategy_cs_momentum_risk_control",
                **cs_selected,
                **cs_results.loc[cs_results["selected"]].iloc[0][
                    [
                        "train_sharpe_ratio",
                        "train_selection_score",
                        "test_sharpe_ratio",
                        "test_selection_score",
                        "full_sharpe_ratio",
                        "full_selection_score",
                        "train_annualized_return",
                        "test_annualized_return",
                        "full_annualized_return",
                        "full_annualized_volatility",
                        "full_maximum_drawdown",
                    ]
                ].to_dict(),
            },
        ]
    )
    selection_summary.to_csv(output_dir / "selected_custom_strategy_params.csv", index=False)

    write_json(
        {
            "train_fraction": train_fraction,
            "train_end_date": str(train_end_date.date()),
            "test_start_date": str(prices.index[train_end_idx + 1].date()),
            "test_end_date": str(prices.index[-1].date()),
            "selection_metric": selection_metric,
            "selected_params": {
                "new_strategy_trend_vol_filter": trend_selected,
                "new_strategy_cs_momentum_risk_control": cs_selected,
            },
        },
        output_dir / "search_summary.json",
    )

    return {
        "new_strategy_trend_vol_filter": trend_selected,
        "new_strategy_cs_momentum_risk_control": cs_selected,
    }
