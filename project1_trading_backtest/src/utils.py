from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd


DATE_COLUMN_CANDIDATES = ["date", "datetime", "timestamp", "trading_date"]
TICKER_COLUMN_CANDIDATES = ["ticker", "symbol", "stock", "asset", "security"]
PRICE_COLUMN_CANDIDATES = [
    "close",
    "adj_close",
    "adj close",
    "adjusted_close",
    "close_price",
    "price",
]


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp_string() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def setup_logger(log_path: str | Path, also_stream: bool = False) -> logging.Logger:
    logger = logging.getLogger(str(log_path))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if also_stream:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


def normalize_column_name(name: Any) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def normalize_weights(
    raw_weights: pd.Series,
    columns: Iterable[str],
    current_prices: pd.Series | None = None,
    max_total_weight: float = 1.0,
    max_weight_per_asset: float = 1.0,
) -> pd.Series:
    weights = pd.Series(0.0, index=pd.Index(list(columns)), dtype=float)
    if raw_weights is None:
        return weights

    aligned = raw_weights.reindex(weights.index).fillna(0.0).astype(float)
    aligned = aligned.clip(lower=0.0, upper=max_weight_per_asset)

    if current_prices is not None:
        available = current_prices.reindex(weights.index).fillna(np.nan)
        tradable = available.notna() & np.isfinite(available) & (available > 0)
        aligned = aligned.where(tradable, 0.0)

    total = float(aligned.sum())
    if total > max_total_weight and total > 0:
        aligned *= max_total_weight / total

    return aligned


def annualization_factor(freq: str = "daily") -> int:
    mapping = {"daily": 252, "weekly": 52, "monthly": 12}
    return mapping.get(freq, 252)


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    if b == 0 or np.isnan(b):
        return default
    return a / b


def write_json(data: Dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def float_dict(d: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        try:
            out[k] = float(v)
        except Exception:
            continue
    return out


def dataframe_to_markdown(df: pd.DataFrame, digits: int = 4) -> str:
    if df.empty:
        return "(empty table)"
    tmp = df.copy()
    for col in tmp.columns:
        if pd.api.types.is_numeric_dtype(tmp[col]):
            tmp[col] = tmp[col].map(lambda x: f"{x:.{digits}f}" if pd.notna(x) else "")
    header = "| " + " | ".join([str(c) for c in tmp.columns]) + " |"
    sep = "| " + " | ".join(["---"] * len(tmp.columns)) + " |"
    rows: List[str] = []
    for _, row in tmp.iterrows():
        rows.append("| " + " | ".join([str(v) for v in row.values]) + " |")
    return "\n".join([header, sep] + rows)
