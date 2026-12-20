"""Подготовка данных Heart Disease (OpenML ID 43682): reference, drifted и holdout для A/B теста."""

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.config import CATEGORICAL_COLS, DATA_DIR, FEATURE_COLS, NUMERIC_COLS, TARGET_COL

RAW_CACHE = DATA_DIR / "heart_disease_raw.csv"
OPENML_DATA_ID = 43682


def load_raw_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CACHE.exists():
        df = pd.read_csv(RAW_CACHE)
    else:
        df = fetch_openml(data_id=OPENML_DATA_ID, as_frame=True).frame.copy()
        df.to_csv(RAW_CACHE, index=False)

    for col in CATEGORICAL_COLS + [TARGET_COL]:
        df[col] = df[col].astype(int)
    for col in NUMERIC_COLS:
        df[col] = df[col].astype(float)
    return df[FEATURE_COLS + [TARGET_COL]].reset_index(drop=True)


def apply_drift(df: pd.DataFrame, seed: int = 42, positive_rate: float = 0.25) -> pd.DataFrame:
    """
    Имитирует сдвиг продакшн-потока (переход к профилактическому скринингу пожилой когорты):
      - age += 5 лет;
      - снижение доли положительного класса target=1 с ~53% до 25%;
      - возрастной сдвиг давления, ЧСС и oldpeak у здоровых амбулаторных пациентов.
    """
    rng = np.random.default_rng(seed)
    n_pos = max(30, int(round(len(df) * positive_rate)))
    n_neg = len(df) - n_pos

    pos_pool = df[df[TARGET_COL] == 1]
    neg_pool = df[df[TARGET_COL] == 0]
    pos = pos_pool.sample(n=n_pos, replace=len(pos_pool) < n_pos, random_state=seed)
    neg = neg_pool.sample(n=n_neg, replace=True, random_state=seed + 1)

    drifted = pd.concat([pos, neg], ignore_index=True).sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)
    drifted["age"] += 5.0
    neg_mask = drifted[TARGET_COL] == 0
    drifted.loc[neg_mask, "resting_bp_s"] = (drifted.loc[neg_mask, "resting_bp_s"] + rng.normal(12.0, 4.0, neg_mask.sum())).clip(lower=90.0)
    drifted.loc[neg_mask, "max_heart_rate"] = (drifted.loc[neg_mask, "max_heart_rate"] - rng.normal(14.0, 4.0, neg_mask.sum())).clip(lower=70.0)
    drifted.loc[neg_mask, "oldpeak"] = (drifted.loc[neg_mask, "oldpeak"] + rng.uniform(0.4, 1.0, neg_mask.sum())).round(2)
    return drifted[FEATURE_COLS + [TARGET_COL]]


def prepare_splits() -> None:
    """Формирует reference.csv (обучение модели A), current.csv (дрифт -> обучение модели B) и ab_holdout.csv (A/B тест)."""
    df = load_raw_dataset()
    ref_df, rest_df = train_test_split(df, test_size=0.60, stratify=df[TARGET_COL], random_state=42)
    cur_base, ab_base = train_test_split(rest_df, test_size=0.40, stratify=rest_df[TARGET_COL], random_state=42)

    current_drifted = apply_drift(cur_base, seed=42, positive_rate=0.25)
    ab_holdout = apply_drift(ab_base, seed=100, positive_rate=0.25)

    ref_df.reset_index(drop=True).to_csv(DATA_DIR / "reference.csv", index=False)
    current_drifted.to_csv(DATA_DIR / "current.csv", index=False)
    ab_holdout.to_csv(DATA_DIR / "ab_holdout.csv", index=False)
    print(f"Prepared splits: reference={len(ref_df)}, current={len(current_drifted)}, ab_holdout={len(ab_holdout)}")


if __name__ == "__main__":
    prepare_splits()
