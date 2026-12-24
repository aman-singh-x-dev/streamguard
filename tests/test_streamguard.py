from __future__ import annotations
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import main  # noqa: E402
from app.drift import compute_drift_report, compute_psi  # noqa: E402
from app.ml import generate_anomalies, generate_baseline  # noqa: E402
from app.registry import init_db, reset_system  # noqa: E402

init_db()
client = TestClient(main.app)


def test_psi_healthy_vs_critical_drift():
    base = generate_baseline(300, seed=10)
    same = generate_baseline(200, seed=11)
    shifted = generate_baseline(150, seed=12, shift_sigma=2.5)

    r_healthy = compute_drift_report(base, same)
    r_drift = compute_drift_report(base, shifted)

    assert r_healthy["status"] == "HEALTHY"
    assert r_healthy["max_psi"] < 0.15
    assert r_drift["status"] == "CRITICAL_DRIFT"
    assert r_drift["max_psi"] >= 1.0


def test_stream_scoring_anomaly_detection_and_metrics():
    reset_system()
    # Anomaly burst should flag anomalies
    burst = client.post("/api/stream/step", json={"count": 8, "mode": "anomaly"})
    assert burst.status_code == 200
    events = burst.json()["events"]
    assert sum(1 for e in events if e["is_anomaly"]) >= 6

    # Single explicit anomaly endpoint
    spike = client.post(
        "/api/score",
        json={
            "latency_ms": 620.0,
            "amount_inr": 35000.0,
            "error_rate": 0.42,
            "tx_velocity": 80.0,
            "cpu_pct": 96.0,
            "payload_kb": 180.0,
        },
    )
    assert spike.status_code == 200
    assert spike.json()["is_anomaly"] is True

    # Prometheus metrics exposition
    m = client.get("/metrics")
    assert m.status_code == 200
    assert "streamguard_events_total" in m.text
    assert "streamguard_feature_psi" in m.text


def test_model_retrain_and_rollback():
    reset_system()
    r1 = client.post("/api/model/retrain", json={"contamination": 0.04})
    assert r1.status_code == 200
    new_ver = r1.json()["active_model"]["version"]
    assert new_ver == "v2"

    rb = client.post("/api/model/rollback", json={"version": "v1"})
    assert rb.status_code == 200
    assert rb.json()["active_model"]["version"] == "v1"

    missing = client.post("/api/model/rollback", json={"version": "v999"})
    assert missing.status_code == 404
    assert client.post("/api/demo/reset").status_code == 200
