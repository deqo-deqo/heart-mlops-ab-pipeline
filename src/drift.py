"""Расчёт Data Drift (PSI + KS-тест) для сенсора / ветвления в Airflow DAG."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import KS_PVALUE_THRESHOLD, NUMERIC_COLS, PSI_THRESHOLD


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI): <0.1 нет дрифта, 0.1-0.2 умеренный, >0.2 значимый дрифт."""
    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_hist, _ = np.histogram(reference, bins=edges)
    cur_hist, _ = np.histogram(current, bins=edges)

    eps = 1e-4
    ref_pct = np.clip(ref_hist / max(1, len(reference)), eps, None)
    cur_pct = np.clip(cur_hist / max(1, len(current)), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict[str, Any]:
    """Оценивает дрифт по числовым признакам (PSI + двухвыборочный KS-тест)."""
    per_feature: dict[str, dict[str, Any]] = {}
    for col in NUMERIC_COLS:
        psi = compute_psi(ref_df[col].to_numpy(), cur_df[col].to_numpy())
        ks = ks_2samp(ref_df[col], cur_df[col])
        per_feature[col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks.statistic), 4),
            "ks_pvalue": round(float(ks.pvalue), 6),
            "drifted": bool(psi > PSI_THRESHOLD or ks.pvalue < KS_PVALUE_THRESHOLD),
        }

    max_psi = max(v["psi"] for v in per_feature.values())
    drifted_cols = [c for c, v in per_feature.items() if v["drifted"]]
    return {
        "max_psi": round(max_psi, 4),
        "psi_threshold": PSI_THRESHOLD,
        "drifted_columns": drifted_cols,
        "drift_detected": bool(max_psi > PSI_THRESHOLD),
        "per_feature": per_feature,
    }
