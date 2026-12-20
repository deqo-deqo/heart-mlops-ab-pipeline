"""
Этап 5: Симуляция A/B трафика через Flask-роутер (70/30 и 50/50), расчёт ML-метрик,
статистической значимости (t-test, chi-square), бизнес-метрик и перевод лучшей модели в Production.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from mlflow.tracking import MlflowClient
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.config import (
    DATA_DIR,
    FEATURE_COLS,
    FLASK_HOST,
    FLASK_PORT,
    LOGS_DIR,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    REPORTS_DIR,
    TARGET_COL,
)

BASE_URL = f"http://{FLASK_HOST}:{FLASK_PORT}"
LOG_FILE = LOGS_DIR / "ab_predictions.csv"


def simulate_ab_traffic(n_phase1: int = 240, n_phase2: int = 360) -> None:
    """Отправляет реальные HTTP-запросы в Flask A/B-роутер с динамической сменой сплита 70/30 -> 50/50."""
    if LOG_FILE.exists():
        LOG_FILE.unlink()

    holdout = pd.read_csv(DATA_DIR / "ab_holdout.csv")
    rng = np.random.default_rng(42)

    phases = [("70/30", 30, n_phase1), ("50/50", 50, n_phase2)]
    user_id = 1000
    for label, pct_b, n_req in phases:
        resp = requests.post(f"{BASE_URL}/config", json={"traffic_b_pct": pct_b}, timeout=5)
        resp.raise_for_status()
        print(f"Traffic split set to {label}: {resp.json()}")

        indices = rng.choice(len(holdout), size=n_req, replace=True)
        for idx in indices:
            row = holdout.iloc[idx]
            payload = {
                "user_id": user_id,
                "features": {col: float(row[col]) for col in FEATURE_COLS},
                "true_label": int(row[TARGET_COL]),
            }
            r = requests.post(f"{BASE_URL}/predict", json=payload, timeout=5)
            r.raise_for_status()
            user_id += 1

    print(f"Sent {n_phase1 + n_phase2} A/B requests -> logged to {LOG_FILE}")


def _group_metrics(df: pd.DataFrame) -> dict[str, Any]:
    y_true = df["true_label"].astype(int).to_numpy()
    y_pred = df["prediction"].astype(int).to_numpy()
    y_prob = df["probability"].astype(float).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Бизнес-метрики медицинского скрининга:
    # ложный вызов кардиолога (FP) = $250, пропуск заболевания (FN) = $2500
    cost_per_1000 = ((fp * 250) + (fn * 2500)) / max(1, len(df)) * 1000
    return {
        "n_requests": int(len(df)),
        "model_version": str(df["model_version"].iloc[0]),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "false_alarm_rate": round(float(fp / max(1, len(df))), 4),
        "missed_diagnosis_rate": round(float(fn / max(1, len(df))), 4),
        "clinical_cost_per_1000_usd": round(float(cost_per_1000), 2),
    }


def plot_ab_results(df_a: pd.DataFrame, df_b: pd.DataFrame, summary: dict[str, Any], out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    metrics_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    plot_df = pd.DataFrame(
        {
            "Метрика": metrics_names * 2,
            "Значение": [summary["variant_A"][m] for m in metrics_names] + [summary["variant_B"][m] for m in metrics_names],
            "Модель": ["A (Production v1)"] * len(metrics_names) + ["B (Staging v2 AutoML)"] * len(metrics_names),
        }
    )
    sns.barplot(data=plot_df, x="Метрика", y="Значение", hue="Модель", palette={"A (Production v1)": "#64748b", "B (Staging v2 AutoML)": "#0b6bcb"}, ax=axes[0])
    axes[0].set_ylim(0, 1.18)
    axes[0].legend(loc="lower right", frameon=True, fontsize=8.5)
    axes[0].set_title(f"ML-метрики A vs B (p={summary['stat_tests']['chi2_pvalue']:.4f})", fontweight="bold")
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.2f", padding=2, fontsize=8)

    for ax, sub, title in [
        (axes[1], df_a, f"Confusion Matrix: A (v{summary['variant_A']['model_version']})"),
        (axes[2], df_b, f"Confusion Matrix: B (v{summary['variant_B']['model_version']})"),
    ]:
        cm = confusion_matrix(sub["true_label"].astype(int), sub["prediction"].astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(title, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def analyze_and_promote(auto_promote: bool = True) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    logs = pd.read_csv(LOG_FILE)
    df_a = logs[logs["variant"] == "A"].copy()
    df_b = logs[logs["variant"] == "B"].copy()

    m_a = _group_metrics(df_a)
    m_b = _group_metrics(df_b)

    correct_a = (df_a["true_label"].astype(int) == df_a["prediction"].astype(int)).astype(int).to_numpy()
    correct_b = (df_b["true_label"].astype(int) == df_b["prediction"].astype(int)).astype(int).to_numpy()

    t_stat, t_pval = ttest_ind(correct_b, correct_a, equal_var=False)
    contingency = np.array([[correct_a.sum(), len(correct_a) - correct_a.sum()], [correct_b.sum(), len(correct_b) - correct_b.sum()]])
    chi2_stat, chi2_pval, _, _ = chi2_contingency(contingency)

    significant = bool(chi2_pval < 0.05 and t_pval < 0.05)
    promote_decision = bool(significant and m_b["f1"] > m_a["f1"] and m_b["accuracy"] > m_a["accuracy"])

    summary = {
        "total_requests": int(len(logs)),
        "traffic_split_observed": {
            "A_pct": round(len(df_a) / len(logs) * 100, 1),
            "B_pct": round(len(df_b) / len(logs) * 100, 1),
        },
        "variant_A": m_a,
        "variant_B": m_b,
        "stat_tests": {
            "welch_t_stat": round(float(t_stat), 4),
            "welch_t_pvalue": round(float(t_pval), 6),
            "chi2_stat": round(float(chi2_stat), 4),
            "chi2_pvalue": round(float(chi2_pval), 6),
            "statistically_significant_p_lt_0_05": significant,
        },
        "business_impact": {
            "cost_savings_per_1000_usd": round(m_a["clinical_cost_per_1000_usd"] - m_b["clinical_cost_per_1000_usd"], 2),
            "f1_lift": round(m_b["f1"] - m_a["f1"], 4),
            "accuracy_lift": round(m_b["accuracy"] - m_a["accuracy"], 4),
        },
        "promote_to_production": promote_decision,
    }

    plot_ab_results(df_a, df_b, summary, REPORTS_DIR / "ab_comparison.png")
    (REPORTS_DIR / "ab_test_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if auto_promote and promote_decision:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        client.transition_model_version_stage(
            name=MLFLOW_MODEL_NAME,
            version=m_b["model_version"],
            stage="Production",
            archive_existing_versions=True,
        )
        try:
            requests.post(f"{BASE_URL}/reload", timeout=5)
        except Exception:
            pass
        print(f"PROMOTED {MLFLOW_MODEL_NAME} v{m_b['model_version']} -> Production (archived v{m_a['model_version']})")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    simulate_ab_traffic()
    analyze_and_promote(auto_promote=True)
