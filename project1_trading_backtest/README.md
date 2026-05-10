# Project 1: Trading Backtest

This directory contains the complete INDENG 231 trading backtesting project.

## Scope

- Runnable daily-close backtesting engine
- Extensible strategy interface
- Single-stock and portfolio backtesting
- Standardized outputs for metrics, NAV, returns, weights, trades, and logs
- Two benchmark portfolio strategies and two new strategies
- Report with design, implementation, assumptions, and evaluation

## Main Files

```text
project1_trading_backtest/
  configs/default_config.json
  data/nasdaq100_daily_5y.csv
  outputs/
  src/
  main.py
  README.md
  report_project1.md
```

## Run Commands

From the repository root:

```bash
python3 run_project1.py
python3 run_project1.py --single-stock AAPL
python3 run_project1.py --verbose
```

From this directory:

```bash
python3 main.py
python3 main.py --single-stock AAPL
python3 main.py --verbose
```

## Notes

- The engine enforces long-only weights, no leverage, and daily-close information timing.
- `--verbose` is optional. By default, detailed per-day logs are written only to `outputs/.../experiment.log`.
- The finalized report is `report_project1.md`.
