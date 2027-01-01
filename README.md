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

## API Reference

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/health` | `GET` | Liveness and active model summary |
| `/api/overview` | `GET` | Active model, drift report, stats, recent events |
| `/api/score` | `POST` | Score one telemetry event and broadcast over WebSocket |
| `/api/score/batch` | `POST` | Validate and score 1–50 events in one request |
| `/api/events` | `GET` | Fetch recent events (`?verdict=ANOMALY\|NORMAL&limit=N`) |
| `/api/events/export.csv` | `GET` | Download latest 200 scored telemetry events as CSV |
| `/api/models/{version}` | `GET` | Inspect model metadata, checksum, and confusion matrix |
| `/api/models/{version}/events` | `GET` | Fetch recent telemetry events scored by a model version |
| `/api/features` | `GET` | Return monitored feature definitions and baseline specs |
| `/api/model/retrain` | `POST` | Retrain a new IsolationForest version with chosen contamination |
| `/api/model/rollback` | `POST` | Atomically switch the active model version |
| `/metrics` | `GET` | Prometheus exposition metrics |
| `/api/drift` | `GET` | Compute live PSI and KS-test drift snapshot against baseline |
| `/api/models` | `GET` | List all registered model versions ordered newest-first |
| `/api/events/{event_id}` | `GET` | Inspect a single scored event and feature Z-scores |
| `/api/events` | `DELETE` | Clear scored events while keeping baseline & models |
| `/ws/stream` | `WS` | Live snapshot, score, batch, and rollback stream |

## Drift Threshold Guide (PSI)

| PSI Range | Status | Recommended Action |
| :--- | :--- | :--- |
| `< 0.10` | Healthy | Continue monitoring |
| `0.10 – 0.25` | Moderate Shift | Review feature Z-scores and recent traffic |
| `> 0.25` | Critical Drift | Retrain a new version and validate holdout F1 |

## Monitored Telemetry Features

| Feature | Signal |
| :--- | :--- |
| `latency_ms` | API / service response latency (ms) |
| `amount_inr` | Transaction value in INR |
| `error_rate` | Fraction of failed requests (`0.0 – 1.0`) |
| `tx_velocity` | Requests / transactions per window |
| `cpu_pct` | Host CPU utilization percentage |
| `payload_kb` | Request/response payload size (KB) |

## Verification & Deployment

- Run `pytest -v` before pushing changes; tests cover drift math, strict HTTP `422` validation on NaN/Inf/negative inputs, batch scoring, WebSocket streaming, rollback, and CSV exports.
- Deployed via `render.yaml` with zero external database or API keys required (SQLite auto-initializes and seeds baseline model `v1` on first boot).
