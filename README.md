# ML-процесс от мониторинга Data Drift до A/B теста (Airflow + PyCaret + MLflow + Flask)

Полный production-пайплайн автоматического переобучения ML-модели классификации заболеваний сердца (**Heart Disease**, OpenML ID 43682):
**Мониторинг дрифта (Airflow + PSI/KS) → AutoML (PyCaret) → MLflow Model Registry (`Staging` → `Production`) → A/B тест (Flask API-роутер) → Статистический и бизнес-анализ**.

---

## Архитектура и этапы работы

| Этап | Компонент | Реализация |
| --- | --- | --- |
| **1** | **Мониторинг Data Drift (Airflow DAG)** | [`dags/drift_retrain_dag.py`](dags/drift_retrain_dag.py) (`@daily`): `BranchPythonOperator` считает PSI и KS-тест ([`src/drift.py`](src/drift.py)). При `max_psi = 1.0675 > 0.20` запускает переобучение, иначе завершается в `no_drift_stop`. |
| **2** | **AutoML с PyCaret** | [`src/retrain_pycaret.py`](src/retrain_pycaret.py): `setup(log_experiment=True)` → `compare_models(sort="F1")` → `finalize_model()` → `save_model()`. Все кандидаты и гиперпараметры логируются в MLflow, лучшая модель (`RandomForestClassifier`, `CV AUC = 0.963`, `CV Accuracy = 0.912`) сохраняется в `models/best_pycaret_model.pkl`. |
| **3** | **MLflow Model Registry** | Базовая модель **A** (`v1`, обучена до дрифта) в стадии **`Production`**. Новая AutoML-модель **B** (`v2`) автоматически регистрируется DAG-ом в стадии **`Staging`**, а после успешного A/B теста переводится в **`Production`** (архивируя `v1`). |
| **4** | **Flask A/B-роутер** | [`app.py`](app.py) (`:5050`): `POST /predict` маршрутизирует запросы между `Production (A)` и `Staging (B)` с динамическим изменением долей (`POST /config`: `70/30` → `50/50`) и логирует все запросы/фичи/предсказания в [`logs/ab_predictions.csv`](logs/ab_predictions.csv). |
| **5** | **Анализ A/B теста** | [`src/analyze_ab.py`](src/analyze_ab.py): расчёт `Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `Confusion Matrix`, Welch t-test, Chi-square (`p < 0.05`) и клинических бизнес-метрик. |

---

## Результаты A/B теста (600 реальных запросов: `70/30` → `50/50`)

| Метрика | Модель A (`Production v1`, до дрифта) | Модель B (`AutoML v2`, переобучена) | Изменение |
| --- | --- | --- | --- |
| **Запросов (N)** | `350` (`58.3%`) | `250` (`41.7%`) | — |
| **Accuracy** | `0.7629` | **`0.9200`** | **`+15.7%`** |
| **F1-score** | `0.6868` | **`0.8387`** | **`+0.152`** |
| **Precision** | `0.5515` | **`0.8387`** | **`+0.287`** |
| **Recall** | `0.9100` | `0.8387` | `-0.071` |
| **ROC-AUC** | `0.8839` | **`0.9674`** | **`+0.084`** |
| **False Alarm Rate (FP/N)** | `21.1%` | **`4.0%`** | **−5.3×** |
| **Клиническая стоимость / 1000 пац.** | `$117,143` | **`$110,000`** | **экономия `$7,143`** |

- **Welch t-test**: `t = 5.5081`, **`p < 0.000001`** (`< 0.05`)
- **Chi-square test**: `χ² = 24.2323`, **`p = 0.000001`** (`< 0.05`)
- **Решение**: различия статистически значимы, модель **B (v2)** автоматически переведена в стадию **`Production`** в MLflow Model Registry.

![Результаты A/B теста](reports/ab_comparison.png)

---

## Структура репозитория

```text
heart-mlops-ab-pipeline/
├── .env.example              # Параметры конфигурации (пороги дрифта, порты, MLflow URI)
├── dags/
│   └── drift_retrain_dag.py  # Apache Airflow DAG (drift check -> PyCaret -> MLflow Staging)
├── src/
│   ├── config.py             # Чтение .env и путей проекта
│   ├── data.py               # Разбиение Heart Disease: reference, current (drifted), ab_holdout
│   ├── drift.py              # Расчёт PSI и KS-теста
│   ├── train_baseline.py     # Обучение и регистрация модели A (Production v1)
│   ├── retrain_pycaret.py    # PyCaret AutoML + регистрация модели B (Staging v2)
│   └── analyze_ab.py         # Симуляция A/B трафика, статтесты, графики и промоушен
├── app.py                    # Flask API-роутер для A/B теста
├── models/                   # Сохранённая лучшая модель PyCaret (.pkl)
├── logs/                     # Лог A/B запросов (ab_predictions.csv)
├── reports/                  # Лидерборд PyCaret, JSON-отчёты и график A/B теста
├── presentation/             # Презентация (PDF и PPTX) со скриншотами Airflow, MLflow, Flask
└── requirements.txt
```

---

## Быстрый запуск (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 1. Подготовить данные (reference, current с дрифтом, ab_holdout)
python -m src.data

# 2. Запустить MLflow Tracking & Registry (:5001)
_MLFLOW_SERVER_FILE_STORE=sqlite:///mlflow.db \
_MLFLOW_SERVER_REGISTRY_STORE=sqlite:///mlflow.db \
_MLFLOW_SERVER_ARTIFACT_ROOT=./mlruns \
_MLFLOW_SERVER_SERVE_ARTIFACTS=true \
python -c "from mlflow.server import app; app.run(host='127.0.0.1', port=5001, threaded=True)"

# 3. Зарегистрировать базовую модель A (Production v1)
python -m src.train_baseline

# 4. Прогнать Airflow DAG (проверка дрифта -> PyCaret AutoML -> Staging v2)
export AIRFLOW_HOME="$PWD/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
airflow db migrate
airflow dags test heart_drift_retrain_pipeline 2026-12-20

# 5. Запустить Flask A/B-роутер (:5050) и провести A/B тест (70/30 -> 50/50)
python app.py
python -m src.analyze_ab
```
