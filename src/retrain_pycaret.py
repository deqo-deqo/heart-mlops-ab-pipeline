"""Этапы 2–3: AutoML переобучение с PyCaret (log_experiment=True) и регистрация модели B в MLflow Staging."""

import json
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from pycaret.classification import compare_models, finalize_model, pull, save_model, setup

from src.config import (
    DATA_DIR,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COL,
)


def run_pycaret_automl() -> dict[str, Any]:
    """
    Полностью автоматический PyCaret AutoML на новых данных (current.csv):
      setup(log_experiment=True) -> compare_models(sort='F1') -> finalize_model -> save_model.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    cur_df = pd.read_csv(DATA_DIR / "current.csv")

    # Включаем автоматическое логирование всех экспериментов PyCaret в MLflow
    setup(
        data=cur_df,
        target=TARGET_COL,
        session_id=42,
        train_size=0.8,
        fold=5,
        log_experiment=True,
        experiment_name=MLFLOW_EXPERIMENT_NAME,
        log_plots=False,
        verbose=False,
        html=False,
    )

    # Перебираем быстрые и сильные алгоритмы классификации с кросс-валидацией
    best_model = compare_models(
        include=["lr", "rf", "et", "gbc", "dt", "nb", "knn", "ada"],
        sort="F1",
        verbose=False,
    )
    leaderboard = pull()
    leaderboard.to_csv(REPORTS_DIR / "pycaret_leaderboard.csv")

    final_model = finalize_model(best_model)
    model_file = MODELS_DIR / "best_pycaret_model"
    save_model(final_model, str(model_file), verbose=False)

    top_row = leaderboard.iloc[0].to_dict()
    if mlflow.active_run() is not None:
        mlflow.end_run()
    with mlflow.start_run(run_name="pycaret_best_model_B_retrained") as run:
        mlflow.log_params({"automl": "PyCaret", "best_estimator": type(best_model).__name__, "dataset": "current_drifted"})
        mlflow.log_metrics(
            {
                "cv_accuracy": float(top_row.get("Accuracy", 0.0)),
                "cv_auc": float(top_row.get("AUC", 0.0)),
                "cv_recall": float(top_row.get("Recall", 0.0)),
                "cv_precision": float(top_row.get("Prec.", 0.0)),
                "cv_f1": float(top_row.get("F1", 0.0)),
            }
        )
        mlflow.sklearn.log_model(final_model, artifact_path="model")
        run_id = run.info.run_id

    result = {
        "run_id": run_id,
        "best_model_name": type(best_model).__name__,
        "cv_f1": round(float(top_row.get("F1", 0.0)), 4),
        "cv_auc": round(float(top_row.get("AUC", 0.0)), 4),
        "cv_accuracy": round(float(top_row.get("Accuracy", 0.0)), 4),
        "saved_path": f"{model_file}.pkl",
    }
    (REPORTS_DIR / "pycaret_retrain_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("PyCaret AutoML finished:", result)
    return result


def register_model_in_staging(run_id: str) -> str:
    """Регистрирует лучшую модель в MLflow Model Registry и переводит её в стадию Staging."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"runs:/{run_id}/model"
    registered = mlflow.register_model(model_uri=model_uri, name=MLFLOW_MODEL_NAME)

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    client.transition_model_version_stage(
        name=MLFLOW_MODEL_NAME,
        version=registered.version,
        stage="Staging",
        archive_existing_versions=False,
    )
    print(f"Model B registered as {MLFLOW_MODEL_NAME} v{registered.version} -> Stage: Staging")
    return registered.version


if __name__ == "__main__":
    res = run_pycaret_automl()
    register_model_in_staging(res["run_id"])
