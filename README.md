# StreamGuard MLOps (`streamguard-mlops`)

Real-time anomaly detection, covariate drift monitoring, model registry versioning, and Prometheus observability pipeline built with **FastAPI**, **scikit-learn (`IsolationForest` + `RobustScaler`)**, **SciPy (`ks_2samp`)**, and **WebSockets**.

## Core Capabilities

- **Anomaly Detection (`backend/app/ml.py`):** Trains a `RobustScaler` + `IsolationForest` pipeline with per-feature Z-score attribution (`top_feature`, `feature_zscores`) and 150-sample holdout F1/precision/recall + confusion matrix validation.
- **Data Drift Monitor (`backend/app/drift.py`):** Computes quantile **Population Stability Index (PSI)** and two-sample **Kolmogorov–Smirnov** p-values across 6 telemetry signals against the training baseline.
- **Model Registry & Rollback (`backend/app/registry.py`):** Persists serialized `pickle` model versions, SHA-256 digests, and holdout confusion metrics in SQLite; supports contamination-tuned retraining (`v2+`) and atomic version rollback (`v1`).
- **Live Streaming & Observability (`backend/app/main.py`):** Exposes `/ws/stream`, `/api/score`, `/api/stream/step` (`normal`, `anomaly`, `drift`), Prometheus `/metrics` (with in-app live preview), and strict HTTP 422 validation on non-finite/negative inputs.

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Run tests:
```bash
pytest -v
```
