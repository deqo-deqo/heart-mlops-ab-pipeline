"""
Этап 4: Flask API-роутер для A/B тестирования моделей из MLflow Model Registry.
  - POST /predict  — распределяет запросы между Production (A) и Staging (B), логирует в logs/ab_predictions.csv
  - GET/POST /config — динамическое изменение доли трафика на модель B (например, 30% -> 50%)
  - POST /reload   — перезагрузка моделей из MLflow Registry без перезапуска
  - GET /health    — статус загруженных версий моделей и текущего сплита
"""

from __future__ import annotations

import csv
import random
import threading
from datetime import datetime, timezone
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from flask import Flask, jsonify, request
from mlflow.tracking import MlflowClient

from src.config import (
    FEATURE_COLS,
    FLASK_HOST,
    FLASK_PORT,
    LOGS_DIR,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    TRAFFIC_SPLIT_B_PCT,
)

app = Flask(__name__)
LOG_FILE = LOGS_DIR / "ab_predictions.csv"
LOG_FIELDS = [
    "timestamp",
    "user_id",
    "variant",
    "model_version",
    "model_stage",
    "traffic_b_pct",
    *FEATURE_COLS,
    "prediction",
    "probability",
    "true_label",
]


class ModelRouterState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.traffic_b_pct: int = TRAFFIC_SPLIT_B_PCT
        self.models: dict[str, dict[str, Any]] = {}
        self.load_models()

    def load_models(self) -> None:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        loaded: dict[str, dict[str, Any]] = {}

        for variant, stage in [("A", "Production"), ("B", "Staging")]:
            versions = client.get_latest_versions(MLFLOW_MODEL_NAME, stages=[stage])
            if versions:
                ver = versions[0].version
                model = mlflow.sklearn.load_model(f"models:/{MLFLOW_MODEL_NAME}/{stage}")
                loaded[variant] = {"model": model, "version": ver, "stage": stage}

        with self.lock:
            self.models = loaded

    def choose_variant(self, user_id: int | None) -> str:
        with self.lock:
            pct_b = self.traffic_b_pct
            has_b = "B" in self.models
        if not has_b:
            return "A"
        bucket = (abs(int(user_id)) % 100) if user_id is not None else random.randint(0, 99)
        return "B" if bucket < pct_b else "A"


state = ModelRouterState()


def append_log(row: dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not LOG_FILE.exists()
    with state.lock, LOG_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


@app.get("/health")
def health():
    with state.lock:
        loaded = {k: {"version": v["version"], "stage": v["stage"]} for k, v in state.models.items()}
        pct_b = state.traffic_b_pct
    return jsonify({"status": "ok", "traffic_split": {"A_pct": 100 - pct_b, "B_pct": pct_b}, "models": loaded})


@app.route("/config", methods=["GET", "POST"])
def config_split():
    if request.method == "POST":
        payload = request.get_json(force=True) or {}
        pct_b = int(payload.get("traffic_b_pct", state.traffic_b_pct))
        if not 0 <= pct_b <= 100:
            return jsonify({"error": "traffic_b_pct must be between 0 and 100"}), 400
        with state.lock:
            state.traffic_b_pct = pct_b
    with state.lock:
        pct_b = state.traffic_b_pct
    return jsonify({"A_pct": 100 - pct_b, "B_pct": pct_b})


@app.post("/reload")
def reload_models():
    state.load_models()
    return health()


@app.post("/predict")
def predict():
    payload = request.get_json(force=True) or {}
    features = payload.get("features")
    if not isinstance(features, dict):
        return jsonify({"error": "Missing 'features' object"}), 400

    user_id = payload.get("user_id")
    true_label = payload.get("true_label")
    variant = state.choose_variant(user_id)

    with state.lock:
        entry = state.models[variant]
        pct_b = state.traffic_b_pct

    row_df = pd.DataFrame([{col: features[col] for col in FEATURE_COLS}])
    pred = int(entry["model"].predict(row_df)[0])
    proba = float(entry["model"].predict_proba(row_df)[0][1]) if hasattr(entry["model"], "predict_proba") else float(pred)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id if user_id is not None else "",
        "variant": variant,
        "model_version": entry["version"],
        "model_stage": entry["stage"],
        "traffic_b_pct": pct_b,
        **{col: features[col] for col in FEATURE_COLS},
        "prediction": pred,
        "probability": round(proba, 6),
        "true_label": "" if true_label is None else int(true_label),
    }
    append_log(record)

    return jsonify(
        {
            "variant": variant,
            "model_version": entry["version"],
            "model_stage": entry["stage"],
            "prediction": pred,
            "probability": round(proba, 4),
        }
    )


if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False)
