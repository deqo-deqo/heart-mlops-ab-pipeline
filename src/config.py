"""Загрузка конфигурации пайплайна из .env и базовые пути проекта."""

import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"
REPORTS_DIR = ROOT_DIR / "reports"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "heart_disease_automl")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "heart-disease-classifier")

PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.20"))
KS_PVALUE_THRESHOLD = float(os.getenv("KS_PVALUE_THRESHOLD", "0.05"))

FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5050"))
TRAFFIC_SPLIT_B_PCT = int(os.getenv("TRAFFIC_SPLIT_B_PCT", "30"))

TARGET_COL = "target"
NUMERIC_COLS = ["age", "resting_bp_s", "cholesterol", "max_heart_rate", "oldpeak"]
CATEGORICAL_COLS = [
    "sex",
    "chest_pain_type",
    "fasting_blood_sugar",
    "resting_ecg",
    "exercise_angina",
    "ST_slope",
]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS
