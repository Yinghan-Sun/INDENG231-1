from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .strategy_base import BacktestResult
from .utils import ensure_dir


class Plotter:
    @staticmethod
    def plot_nav_curves(results: Dict[str, BacktestResult], file_path: str | Path, title: str) -> None:
        ensure_dir(Path(file_path).parent)
        plt.figure(figsize=(12, 6))
        for name, result in results.items():
            result.nav.plot(label=name)
        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel("NAV")
        plt.legend()
        plt.tight_layout()
        plt.savefig(file_path)
        plt.close()

    @staticmethod
    def plot_nav_series(nav: pd.Series, file_path: str | Path, title: str) -> None:
        ensure_dir(Path(file_path).parent)
        plt.figure(figsize=(12, 6))
        nav.plot()
        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel("NAV")
        plt.tight_layout()
        plt.savefig(file_path)
        plt.close()

    @staticmethod
    def plot_drawdown(nav: pd.Series, file_path: str | Path, title: str) -> None:
        ensure_dir(Path(file_path).parent)
        running_max = nav.cummax()
        drawdown = nav / running_max - 1.0
        plt.figure(figsize=(12, 4))
        drawdown.plot()
        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel("Drawdown")
        plt.tight_layout()
        plt.savefig(file_path)
        plt.close()
