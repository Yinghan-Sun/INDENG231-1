from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.backtester import BacktestEngine
from src.custom_strategy_search import tune_custom_strategies
from src.data_loader import DataLoader
from src.plots import Plotter
from src.portfolio import EqualWeightPortfolioConstructor, InverseVolPortfolioConstructor
from src.report_generator import ReportGenerator
from src.strategies import (
    BenchmarkSMACrossoverStrategy,
    BenchmarkTopKMomentumStrategy,
    CrossSectionalMomentumRiskControlStrategy,
    SingleStockBollingerReversionStrategy,
    SingleStockBreakoutStrategy,
    SingleStockMeanReversionStrategy,
    SingleStockMomentumStrategy,
    SingleStockSMACrossoverStrategy,
    TrendVolFilterStrategy,
)
from src.strategy_base import BacktestResult, StrategyBase
from src.utils import ensure_dir, setup_logger, timestamp_string, write_json


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_single_stock_strategies(ticker: str, cfg: dict) -> List[StrategyBase]:
    p = cfg["single_stock_params"]
    return [
        SingleStockMomentumStrategy(
            ticker=ticker,
            lookback=p["momentum_lookback"],
            threshold=p["momentum_threshold"],
        ),
        SingleStockMeanReversionStrategy(
            ticker=ticker,
            lookback=p["mean_reversion_lookback"],
            threshold=p["mean_reversion_threshold"],
        ),
        SingleStockSMACrossoverStrategy(
            ticker=ticker,
            short_window=p["sma_short_window"],
            long_window=p["sma_long_window"],
        ),
        SingleStockBollingerReversionStrategy(
            ticker=ticker,
            window=p["bollinger_window"],
            num_std=p["bollinger_num_std"],
        ),
        SingleStockBreakoutStrategy(
            ticker=ticker,
            lookback=p["breakout_lookback"],
        ),
    ]


def build_portfolio_construction_strategies(cfg: dict) -> List[StrategyBase]:
    p = cfg["portfolio_params"]
    return [
        BenchmarkTopKMomentumStrategy(
            lookback=p["benchmark2_lookback"],
            top_k=p["benchmark2_top_k"],
            constructor=EqualWeightPortfolioConstructor(),
            name="topk_momentum_equal_weight",
        ),
        BenchmarkTopKMomentumStrategy(
            lookback=p["benchmark2_lookback"],
            top_k=p["benchmark2_top_k"],
            constructor=InverseVolPortfolioConstructor(vol_window=p["inverse_vol_window"]),
            name="topk_momentum_inverse_vol",
        ),
    ]


def build_benchmark_and_new_strategies(cfg: dict) -> List[StrategyBase]:
    p = cfg["portfolio_params"]
    custom_params = cfg.get("selected_custom_strategy_params", {})
    new1_params = {
        "lookback_fast": custom_params.get("new_strategy_trend_vol_filter", {}).get(
            "lookback_fast", p["new1_lookback_fast"]
        ),
        "lookback_slow": custom_params.get("new_strategy_trend_vol_filter", {}).get(
            "lookback_slow", p["new1_lookback_slow"]
        ),
        "top_k": custom_params.get("new_strategy_trend_vol_filter", {}).get("top_k", p["new1_top_k"]),
        "trend_window": custom_params.get("new_strategy_trend_vol_filter", {}).get(
            "trend_window", p["new1_trend_window"]
        ),
        "vol_window": custom_params.get("new_strategy_trend_vol_filter", {}).get(
            "vol_window", p["new1_vol_window"]
        ),
        "vol_quantile": custom_params.get("new_strategy_trend_vol_filter", {}).get(
            "vol_quantile", p["new1_vol_quantile"]
        ),
        "breadth_threshold": custom_params.get("new_strategy_trend_vol_filter", {}).get(
            "breadth_threshold", p["new1_breadth_threshold"]
        ),
        "weak_regime_exposure_cap": custom_params.get("new_strategy_trend_vol_filter", {}).get(
            "weak_regime_exposure_cap", p["new1_weak_regime_exposure_cap"]
        ),
        "max_position_cap": custom_params.get("new_strategy_trend_vol_filter", {}).get(
            "max_position_cap", p["new1_max_position_cap"]
        ),
    }
    new2_params = {
        "lookback_fast": custom_params.get("new_strategy_cs_momentum_risk_control", {}).get(
            "lookback_fast", p["new2_lookback_fast"]
        ),
        "lookback_slow": custom_params.get("new_strategy_cs_momentum_risk_control", {}).get(
            "lookback_slow", p["new2_lookback_slow"]
        ),
        "top_k": custom_params.get("new_strategy_cs_momentum_risk_control", {}).get(
            "top_k", p["new2_top_k"]
        ),
        "trend_window": custom_params.get("new_strategy_cs_momentum_risk_control", {}).get(
            "trend_window", p["new2_trend_window"]
        ),
        "vol_window": custom_params.get("new_strategy_cs_momentum_risk_control", {}).get(
            "vol_window", p["new2_vol_window"]
        ),
        "breadth_threshold": custom_params.get("new_strategy_cs_momentum_risk_control", {}).get(
            "breadth_threshold", p["new2_breadth_threshold"]
        ),
        "weak_regime_exposure_cap": custom_params.get("new_strategy_cs_momentum_risk_control", {}).get(
            "weak_regime_exposure_cap", p["new2_weak_regime_exposure_cap"]
        ),
        "max_position_cap": custom_params.get("new_strategy_cs_momentum_risk_control", {}).get(
            "max_position_cap", p["new2_max_position_cap"]
        ),
    }
    return [
        BenchmarkSMACrossoverStrategy(
            short_window=p["benchmark1_short_window"],
            long_window=p["benchmark1_long_window"],
            constructor=EqualWeightPortfolioConstructor(),
            name="benchmark1_sma_equal_weight",
        ),
        BenchmarkTopKMomentumStrategy(
            lookback=p["benchmark2_lookback"],
            top_k=p["benchmark2_top_k"],
            constructor=EqualWeightPortfolioConstructor(),
            name="benchmark2_topk_equal_weight",
        ),
        TrendVolFilterStrategy(
            lookback_fast=int(new1_params["lookback_fast"]),
            lookback_slow=int(new1_params["lookback_slow"]),
            top_k=int(new1_params["top_k"]),
            trend_window=int(new1_params["trend_window"]),
            vol_window=int(new1_params["vol_window"]),
            vol_quantile=float(new1_params["vol_quantile"]),
            breadth_threshold=float(new1_params["breadth_threshold"]),
            weak_regime_exposure_cap=float(new1_params["weak_regime_exposure_cap"]),
            max_position_cap=float(new1_params["max_position_cap"]),
            constructor=InverseVolPortfolioConstructor(vol_window=int(new1_params["vol_window"])),
            name="new_strategy_trend_vol_filter",
        ),
        CrossSectionalMomentumRiskControlStrategy(
            lookback_fast=int(new2_params["lookback_fast"]),
            lookback_slow=int(new2_params["lookback_slow"]),
            top_k=int(new2_params["top_k"]),
            vol_window=int(new2_params["vol_window"]),
            trend_window=int(new2_params["trend_window"]),
            breadth_threshold=float(new2_params["breadth_threshold"]),
            weak_regime_exposure_cap=float(new2_params["weak_regime_exposure_cap"]),
            max_position_cap=float(new2_params["max_position_cap"]),
            constructor=InverseVolPortfolioConstructor(vol_window=int(new2_params["vol_window"])),
            name="new_strategy_cs_momentum_risk_control",
        ),
    ]


def run_group(
    prices: pd.DataFrame,
    strategies: List[StrategyBase],
    engine: BacktestEngine,
    group_dir: Path,
) -> Dict[str, BacktestResult]:
    results: Dict[str, BacktestResult] = {}
    for strategy in strategies:
        result = engine.run(prices=prices, strategy=strategy)
        results[strategy.name] = result
        strategy_dir = ensure_dir(group_dir / strategy.name)
        BacktestEngine.save_result(result, strategy_dir)
        Plotter.plot_nav_series(result.nav, strategy_dir / "nav.png", f"NAV - {strategy.name}")
        Plotter.plot_drawdown(result.nav, strategy_dir / "drawdown.png", f"Drawdown - {strategy.name}")
    return results


def save_group_summary(results: Dict[str, BacktestResult], out_file: Path) -> pd.DataFrame:
    summary = pd.DataFrame({name: res.metrics for name, res in results.items()}).T
    summary.index.name = "strategy"
    summary = summary.sort_values("sharpe_ratio", ascending=False)
    summary.to_csv(out_file)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Nasdaq-100 daily close backtesting project")
    parser.add_argument("--config", default="configs/default_config.json", help="Path to JSON config")
    parser.add_argument("--data", default=None, help="Override data path")
    parser.add_argument("--single-stock", default=None, help="Override single-stock ticker")
    parser.add_argument("--output-root", default="outputs", help="Root output directory")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Also stream detailed per-day logs to the console in addition to experiment.log",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.data is not None:
        config["data_path"] = args.data
    if args.single_stock is not None:
        config["single_stock_ticker"] = args.single_stock.upper()

    run_id = timestamp_string()
    run_dir = ensure_dir(Path(args.output_root) / f"run_{run_id}")
    logger = setup_logger(run_dir / "experiment.log", also_stream=args.verbose)

    write_json(config, run_dir / "config_used.json")
    logger.info("Starting run in %s", run_dir)
    logger.info("Using data path: %s", config["data_path"])

    loader = DataLoader(config["data_path"])
    prices = loader.load_prices()
    logger.info("Loaded price matrix with shape %s", prices.shape)

    ticker = config["single_stock_ticker"].upper()
    if ticker not in prices.columns:
        raise ValueError(
            f"Single-stock ticker {ticker} not found in dataset. Available examples: {prices.columns[:10].tolist()}"
        )

    engine = BacktestEngine(
        initial_cash=config["initial_cash"],
        transaction_cost_bps=config["transaction_cost_bps"],
        logger=logger,
    )

    single_dir = ensure_dir(run_dir / "single_stock")
    single_prices = prices[[ticker]].copy()
    single_strategies = build_single_stock_strategies(ticker, config)
    single_results = run_group(single_prices, single_strategies, engine, single_dir)
    single_summary = save_group_summary(single_results, single_dir / "single_stock_metrics.csv")
    Plotter.plot_nav_curves(single_results, single_dir / "single_stock_nav_comparison.png", f"Single-Stock NAV Comparison - {ticker}")

    portfolio_dir = ensure_dir(run_dir / "portfolio")
    construction_dir = ensure_dir(portfolio_dir / "construction_comparison")
    construction_strategies = build_portfolio_construction_strategies(config)
    construction_results = run_group(prices, construction_strategies, engine, construction_dir)
    construction_summary = save_group_summary(construction_results, construction_dir / "portfolio_construction_metrics.csv")
    Plotter.plot_nav_curves(
        construction_results,
        construction_dir / "portfolio_construction_nav_comparison.png",
        "Portfolio Construction Comparison",
    )

    custom_search_dir = ensure_dir(portfolio_dir / "custom_strategy_search")
    selected_custom_strategy_params = tune_custom_strategies(
        prices=prices,
        search_config=config.get("custom_strategy_search", {}),
        output_dir=custom_search_dir,
    )
    if selected_custom_strategy_params:
        config["selected_custom_strategy_params"] = selected_custom_strategy_params
        write_json(selected_custom_strategy_params, run_dir / "selected_custom_strategy_params.json")
        logger.info("Selected custom strategy parameters: %s", selected_custom_strategy_params)

    benchmark_dir = ensure_dir(portfolio_dir / "benchmark_vs_new")
    benchmark_strategies = build_benchmark_and_new_strategies(config)
    benchmark_results = run_group(prices, benchmark_strategies, engine, benchmark_dir)
    benchmark_summary = save_group_summary(benchmark_results, benchmark_dir / "benchmark_vs_new_metrics.csv")
    Plotter.plot_nav_curves(
        benchmark_results,
        benchmark_dir / "benchmark_vs_new_nav_comparison.png",
        "Benchmarks vs New Strategies",
    )

    all_results = {}
    all_results.update(single_results)
    all_results.update(construction_results)
    all_results.update(benchmark_results)
    all_summary = save_group_summary(all_results, run_dir / "all_strategy_metrics.csv")

    reporter = ReportGenerator()
    reporter.generate_summary_markdown(
        single_results=single_results,
        portfolio_results=benchmark_results,
        file_path=run_dir / "summary_report.md",
    )

    logger.info("Single-stock summary:\n%s", single_summary.to_string())
    logger.info("Construction summary:\n%s", construction_summary.to_string())
    logger.info("Benchmark summary:\n%s", benchmark_summary.to_string())
    logger.info("All strategies summary saved to %s", run_dir / "all_strategy_metrics.csv")

    print(f"Run completed. Outputs saved to: {run_dir}")
    print("Top strategies by Sharpe ratio:")
    print(all_summary[["sharpe_ratio", "annualized_return", "annualized_volatility", "maximum_drawdown"]].head(10))


if __name__ == "__main__":
    main()
