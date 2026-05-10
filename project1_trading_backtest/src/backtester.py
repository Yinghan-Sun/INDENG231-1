from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .metrics import PerformanceEvaluator
from .strategy_base import BacktestResult, StrategyBase
from .utils import ensure_dir, normalize_weights, write_json


class BacktestEngine:
    def __init__(
        self,
        initial_cash: float = 1_000_000.0,
        transaction_cost_bps: float = 0.0,
        evaluator: Optional[PerformanceEvaluator] = None,
        logger=None,
    ) -> None:
        self.initial_cash = float(initial_cash)
        self.transaction_cost_bps = float(transaction_cost_bps)
        self.evaluator = evaluator or PerformanceEvaluator()
        self.logger = logger

    def run(self, prices: pd.DataFrame, strategy: StrategyBase) -> BacktestResult:
        prices = prices.copy().sort_index()
        returns = prices.pct_change(fill_method=None)
        columns = prices.columns
        dates = prices.index

        if len(prices) <= strategy.min_history:
            raise ValueError(
                f"Not enough rows for strategy {strategy.name}. Need > {strategy.min_history}, got {len(prices)}."
            )

        start_idx = max(int(strategy.min_history), 1)

        weights_post_prev = pd.Series(0.0, index=columns, dtype=float)
        cash_weight_post_prev = 1.0
        nav_post_prev = self.initial_cash

        nav_records = []
        return_records = []
        weight_records = []
        trade_records = []
        detail_records = []

        initial_anchor_date = dates[start_idx - 1]
        nav_records.append({"date": initial_anchor_date, "nav": nav_post_prev})

        strategy.prepare_backtest(prices)
        try:
            for t in range(start_idx, len(dates)):
                current_date = dates[t]
                previous_date = dates[t - 1]
                today_returns = returns.iloc[t].fillna(0.0)

                stock_values_pre = nav_post_prev * weights_post_prev * (1.0 + today_returns)
                cash_value_pre = nav_post_prev * cash_weight_post_prev
                nav_pre = float(stock_values_pre.sum() + cash_value_pre)

                if nav_pre <= 0:
                    raise ValueError("Portfolio NAV became non-positive during the backtest.")

                weights_pre = stock_values_pre / nav_pre
                weights_pre = weights_pre.fillna(0.0)
                cash_weight_pre = float(cash_value_pre / nav_pre)

                price_history = prices.iloc[: t + 1]
                current_prices = prices.iloc[t]

                raw_target = strategy.generate_target_weights(price_history)
                target_weights = normalize_weights(
                    raw_target,
                    columns=columns,
                    current_prices=current_prices,
                    max_total_weight=1.0,
                    max_weight_per_asset=strategy.max_weight_per_asset,
                )
                target_cash_weight = float(1.0 - target_weights.sum())

                delta_weights = target_weights - weights_pre
                turnover = float(delta_weights.abs().sum())
                transaction_cost = nav_pre * (self.transaction_cost_bps / 10000.0) * turnover
                nav_post = float(nav_pre - transaction_cost)
                if nav_post <= 0:
                    raise ValueError("Portfolio NAV became non-positive after transaction cost.")

                daily_return = nav_post / nav_post_prev - 1.0

                nav_records.append({"date": current_date, "nav": nav_post})
                return_records.append({"date": current_date, "daily_return": daily_return})

                weight_row = pd.DataFrame([target_weights.values], index=[current_date], columns=columns)
                weight_records.append(weight_row)

                traded = delta_weights[delta_weights.abs() > 1e-12]
                if not traded.empty:
                    trade_df = pd.DataFrame(
                        {
                            "date": current_date,
                            "ticker": traded.index,
                            "price": current_prices.reindex(traded.index).values,
                            "weight_before_trade": weights_pre.reindex(traded.index).values,
                            "target_weight": target_weights.reindex(traded.index).values,
                            "delta_weight": traded.values,
                            "pre_trade_nav": nav_pre,
                            "trade_dollar": traded.values * nav_pre,
                        }
                    )
                    with np.errstate(divide="ignore", invalid="ignore"):
                        trade_df["trade_shares_approx"] = np.where(
                            trade_df["price"].astype(float) > 0,
                            trade_df["trade_dollar"] / trade_df["price"],
                            np.nan,
                        )
                    trade_records.append(trade_df)

                detail_records.append(
                    {
                        "date": current_date,
                        "previous_date": previous_date,
                        "nav_pre_trade": nav_pre,
                        "nav_post_trade": nav_post,
                        "transaction_cost": transaction_cost,
                        "turnover": turnover,
                        "cash_weight_before_trade": cash_weight_pre,
                        "cash_weight_after_trade": target_cash_weight,
                    }
                )

                weights_post_prev = target_weights
                cash_weight_post_prev = target_cash_weight
                nav_post_prev = nav_post

                if self.logger is not None:
                    self.logger.info(
                        "date=%s strategy=%s nav_pre=%.2f nav_post=%.2f ret=%.6f turnover=%.6f cost=%.6f",
                        str(current_date.date()) if hasattr(current_date, "date") else str(current_date),
                        strategy.name,
                        nav_pre,
                        nav_post,
                        daily_return,
                        turnover,
                        transaction_cost,
                    )

            nav = pd.DataFrame(nav_records).set_index("date")["nav"]
            daily_returns = pd.DataFrame(return_records).set_index("date")["daily_return"]
            weights = pd.concat(weight_records, axis=0) if weight_records else pd.DataFrame(columns=columns)
            trades = pd.concat(trade_records, axis=0, ignore_index=True) if trade_records else pd.DataFrame(
                columns=[
                    "date",
                    "ticker",
                    "price",
                    "weight_before_trade",
                    "target_weight",
                    "delta_weight",
                    "pre_trade_nav",
                    "trade_dollar",
                    "trade_shares_approx",
                ]
            )
            daily_details = pd.DataFrame(detail_records).set_index("date") if detail_records else pd.DataFrame()
            metrics = self.evaluator.evaluate(daily_returns=daily_returns, nav=nav)

            result = BacktestResult(
                strategy_name=strategy.name,
                nav=nav,
                daily_returns=daily_returns,
                weights=weights,
                trades=trades,
                metrics=metrics,
                config={
                    "initial_cash": self.initial_cash,
                    "transaction_cost_bps": self.transaction_cost_bps,
                    "strategy": strategy.get_config(),
                },
                daily_details=daily_details,
            )
        finally:
            strategy.finalize_backtest()

        return result

    @staticmethod
    def save_result(result: BacktestResult, output_dir: str | Path) -> None:
        output_dir = ensure_dir(output_dir)
        result.nav.to_csv(output_dir / "nav.csv", header=["nav"])
        result.daily_returns.to_csv(output_dir / "daily_returns.csv", header=["daily_return"])
        result.weights.to_csv(output_dir / "weights.csv")
        result.trades.to_csv(output_dir / "trades.csv", index=False)
        if result.daily_details is not None and not result.daily_details.empty:
            result.daily_details.to_csv(output_dir / "daily_details.csv")
        pd.DataFrame([result.metrics]).to_csv(output_dir / "metrics.csv", index=False)
        write_json(result.config, output_dir / "run_config.json")
