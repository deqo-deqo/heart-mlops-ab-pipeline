"""Обучение и регистрация базовой модели A (стадия Production v1) на референсных данных."""

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_DIR,
    FEATURE_COLS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    TARGET_COL,
)


def train_and_register_baseline() -> str:
    """Обучает базовую модель A на до-дрифтовых данных и переводит её в стадию Production."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    ref_df = pd.read_csv(DATA_DIR / "reference.csv")
    X_train, X_val, y_train, y_val = train_test_split(
        ref_df[FEATURE_COLS], ref_df[TARGET_COL], test_size=0.25, stratify=ref_df[TARGET_COL], random_state=42
    )

    model = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    probas = model.predict_proba(X_val)[:, 1]
    metrics = {
        "val_accuracy": round(float(accuracy_score(y_val, preds)), 4),
        "val_precision": round(float(precision_score(y_val, preds, zero_division=0)), 4),
        "val_recall": round(float(recall_score(y_val, preds, zero_division=0)), 4),
        "val_f1": round(float(f1_score(y_val, preds, zero_division=0)), 4),
        "val_roc_auc": round(float(roc_auc_score(y_val, probas)), 4),
    }

    with mlflow.start_run(run_name="baseline_model_A_reference") as run:
        mlflow.log_params({"model_type": "RandomForestClassifier", "dataset": "reference_pre_drift", "n_estimators": 150, "max_depth": 6})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name=MLFLOW_MODEL_NAME)
        run_id = run.info.run_id

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}' and run_id='{run_id}'")
    version = versions[0].version
    client.transition_model_version_stage(
        name=MLFLOW_MODEL_NAME,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"Baseline Model A registered as {MLFLOW_MODEL_NAME} v{version} (Production) | {metrics}")
    return version


if __name__ == "__main__":
    train_and_register_baseline()
