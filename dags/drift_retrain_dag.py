"""
Этап 1–3: Apache Airflow DAG для ежедневного мониторинга data drift (PSI / KS-тест),
автоматического переобучения через PyCaret AutoML и регистрации новой модели в MLflow Staging.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.config import DATA_DIR, PSI_THRESHOLD, REPORTS_DIR
from src.drift import evaluate_drift
from src.retrain_pycaret import register_model_in_staging, run_pycaret_automl


def check_data_drift_task(**context) -> str:
    """
    Сенсор / проверка data drift: считает PSI и KS-тест между reference и current.
    Запускает ветку переобучения только если max_psi > PSI_THRESHOLD (0.20).
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ref_df = pd.read_csv(DATA_DIR / "reference.csv")
    cur_df = pd.read_csv(DATA_DIR / "current.csv")

    report = evaluate_drift(ref_df, cur_df)
    (REPORTS_DIR / "drift_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    context["ti"].xcom_push(key="drift_report", value=report)

    print(f"Drift check: max_psi={report['max_psi']} (threshold={PSI_THRESHOLD}) -> detected={report['drift_detected']}")
    return "retrain_pycaret_automl" if report["drift_detected"] else "no_drift_stop"


def retrain_pycaret_task(**context) -> str:
    """Запускает PyCaret AutoML (setup -> compare_models -> save_model) и передаёт run_id через XCom."""
    result = run_pycaret_automl()
    context["ti"].xcom_push(key="retrain_result", value=result)
    return result["run_id"]


def register_staging_task(**context) -> str:
    """Регистрирует обученную модель в MLflow Model Registry со стадией Staging."""
    run_id = context["ti"].xcom_pull(task_ids="retrain_pycaret_automl")
    return register_model_in_staging(run_id)


default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

with DAG(
    dag_id="heart_drift_retrain_pipeline",
    description="Data drift check (PSI/KS) -> PyCaret AutoML -> MLflow Staging",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["mlops", "drift", "pycaret", "mlflow"],
) as dag:
    check_drift = BranchPythonOperator(
        task_id="check_data_drift",
        python_callable=check_data_drift_task,
    )

    retrain_automl = PythonOperator(
        task_id="retrain_pycaret_automl",
        python_callable=retrain_pycaret_task,
    )

    register_staging = PythonOperator(
        task_id="register_model_staging",
        python_callable=register_staging_task,
    )

    no_drift_stop = EmptyOperator(task_id="no_drift_stop")

    check_drift >> [retrain_automl, no_drift_stop]
    retrain_automl >> register_staging
