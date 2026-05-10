from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from .strategy_base import BacktestResult
from .utils import dataframe_to_markdown, ensure_dir


class ReportGenerator:
    def generate_summary_markdown(
        self,
        single_results: Dict[str, BacktestResult],
        portfolio_results: Dict[str, BacktestResult],
        file_path: str | Path,
    ) -> None:
        ensure_dir(Path(file_path).parent)

        single_metrics = pd.DataFrame(
            {name: result.metrics for name, result in single_results.items()}
        ).T.sort_values("sharpe_ratio", ascending=False)

        portfolio_metrics = pd.DataFrame(
            {name: result.metrics for name, result in portfolio_results.items()}
        ).T.sort_values("sharpe_ratio", ascending=False)

        single_table = dataframe_to_markdown(
            single_metrics.reset_index().rename(columns={"index": "strategy"})
        )
        portfolio_table = dataframe_to_markdown(
            portfolio_metrics.reset_index().rename(columns={"index": "strategy"})
        )

        text = f"""# Experiment Summary

## Single-Stock Metrics

{single_table}

## Portfolio Metrics

{portfolio_table}
"""

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text)
