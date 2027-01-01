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
    assert "streamguard_max_psi" in m.text


def test_model_retrain_and_rollback():
    reset_system()
    r1 = client.post("/api/model/retrain", json={"contamination": 0.08})
    assert r1.status_code == 200
    active = r1.json()["active_model"]
    assert active["version"] == "v2"
    assert active["contamination"] == 0.08
    assert len(active["checksum_prefix"]) == 12
    assert active["checksum"].startswith(active["checksum_prefix"])
    conf = active["confusion"]
    assert conf["holdout_total"] == 150
    assert conf["tp"] + conf["fp"] + conf["fn"] + conf["tn"] == 150

    rb = client.post("/api/model/rollback", json={"version": "v1"})
    assert rb.status_code == 200
    assert rb.json()["active_model"]["version"] == "v1"

    missing = client.post("/api/model/rollback", json={"version": "v999"})
    assert missing.status_code == 404
    assert client.post("/api/demo/reset").status_code == 200


def test_strict_input_validation_422():
    reset_system()
    valid = {
        "latency_ms": 80.0,
        "amount_inr": 2400.0,
        "error_rate": 0.01,
        "tx_velocity": 14.0,
        "cpu_pct": 42.0,
        "payload_kb": 18.0,
    }

    # Negative values rejected
    for field in valid:
        bad = {**valid, field: -0.5}
        res = client.post("/api/score", json=bad)
        assert res.status_code == 422, f"Expected 422 for negative {field}"

    # String NaN / Inf rejected
    for bad_val in ("NaN", "inf", "-inf", "Infinity"):
        res = client.post("/api/score", json={**valid, "latency_ms": bad_val})
        assert res.status_code == 422

    # Raw JSON NaN / Infinity tokens rejected
    for raw_token in ("NaN", "Infinity", "-Infinity"):
        raw_body = (
            '{"latency_ms": '
            + raw_token
            + ', "amount_inr": 2400, "error_rate": 0.01, "tx_velocity": 14, "cpu_pct": 42, "payload_kb": 18}'
        )
        res = client.post("/api/score", content=raw_body, headers={"Content-Type": "application/json"})
        assert res.status_code == 422

    # Invalid contamination & stream mode/count rejected
    assert client.post("/api/model/retrain", json={"contamination": 0.0}).status_code == 422
    assert client.post("/api/model/retrain", json={"contamination": 0.6}).status_code == 422
    assert client.post("/api/model/retrain", json={"contamination": "NaN"}).status_code == 422
    assert client.post("/api/stream/step", json={"count": 0, "mode": "normal"}).status_code == 422
    assert client.post("/api/stream/step", json={"count": 5, "mode": "bogus"}).status_code == 422


def test_websocket_snapshot_and_live_score_broadcast():
    reset_system()
    with client.websocket_connect("/ws/stream") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        assert snap["overview"]["active_model"]["version"] == "v1"

        res = client.post(
            "/api/score",
            json={
                "latency_ms": 85.0,
                "amount_inr": 2500.0,
                "error_rate": 0.012,
                "tx_velocity": 14.0,
                "cpu_pct": 41.0,
                "payload_kb": 19.0,
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert "feature_zscores" in data
        assert len(data["feature_zscores"]) == 6

        msg = ws.receive_json()
        assert msg["type"] == "score"
        assert msg["overview"]["stats"]["total_events"] >= 46
    assert client.post("/api/demo/reset").status_code == 200


def test_batch_scoring_and_csv_export():
    reset_system()
    normal_ev = {
        "latency_ms": 80.0,
        "amount_inr": 2400.0,
        "error_rate": 0.011,
        "tx_velocity": 13.0,
        "cpu_pct": 40.0,
        "payload_kb": 18.0,
    }
    spike_ev = {
        "latency_ms": 620.0,
        "amount_inr": 32000.0,
        "error_rate": 0.42,
        "tx_velocity": 82.0,
        "cpu_pct": 97.0,
        "payload_kb": 185.0,
    }

    res = client.post("/api/score/batch", json={"events": [normal_ev, spike_ev]})
    assert res.status_code == 200
    body = res.json()
    assert body["scored"] == 2
    assert body["anomalies"] == 1
    assert body["events"][0]["verdict"] == "NORMAL"
    assert body["events"][1]["verdict"] == "ANOMALY"

    # Empty and oversized (>50) batches must be rejected by strict schema bounds
    assert client.post("/api/score/batch", json={"events": []}).status_code == 422
    assert client.post("/api/score/batch", json={"events": [normal_ev] * 51}).status_code == 422

    csv_res = client.get("/api/events/export.csv")
    assert csv_res.status_code == 200
    assert csv_res.headers["content-type"].startswith("text/csv")
    lines = csv_res.text.strip().splitlines()
    assert lines[0].startswith("id,ts,model_version,verdict,risk_score,top_feature,top_zscore,")
    assert len(lines) >= 3
    assert any(",ANOMALY," in line for line in lines[1:])

    model_v1 = client.get("/api/models/v1")
    assert model_v1.status_code == 200
    assert model_v1.json()["version"] == "v1"
    assert "confusion" in model_v1.json()
    assert client.get("/api/models/v999").status_code == 404

    ev_anom = client.get("/api/events?verdict=ANOMALY&limit=10")
    assert ev_anom.status_code == 200
    assert ev_anom.json()["count"] >= 1
    assert all(e["verdict"] == "ANOMALY" for e in ev_anom.json()["events"])
    assert client.get("/api/events?verdict=INVALID").status_code == 400

    drift_res = client.get("/api/drift?limit=40")
    assert drift_res.status_code == 200 and "max_psi" in drift_res.json()
    models_res = client.get("/api/models")
    assert models_res.status_code == 200 and models_res.json()["count"] >= 1
    h_res = client.get("/health")
    assert h_res.status_code == 200 and h_res.json()["total_events"] >= 1

    first_id = ev_anom.json()["events"][0]["id"]
    single_ev = client.get(f"/api/events/{first_id}")
    assert single_ev.status_code == 200 and single_ev.json()["id"] == first_id
    assert client.get("/api/events/999999").status_code == 404

    clr_ev = client.delete("/api/events")
    assert clr_ev.status_code == 200 and clr_ev.json()["status"] == "cleared"
    assert client.get("/api/events").json()["count"] == 0


def test_drift_insufficient_data_and_stats_api():
    reset_system()
    res = compute_drift_report([], [])
    assert res["status"] == "INSUFFICIENT_DATA"
    assert res["features"] == []

    st = client.get("/api/stats")
    assert st.status_code == 200
    stj = st.json()
    assert stj["total_events"] >= 1
    assert 0.0 <= stj["anomaly_rate_pct"] <= 100.0
    assert stj["model_count"] >= 1 and stj["baseline_size"] >= 20

    assert client.post("/api/demo/reset").status_code == 200


def test_features_and_per_model_events():
    reset_system()
    feat = client.get("/api/features")
    assert feat.status_code == 200
    fj = feat.json()
    assert fj["count"] == 6
    assert {item["name"] for item in fj["features"]} == {
        "latency_ms",
        "amount_inr",
        "error_rate",
        "tx_velocity",
        "cpu_pct",
        "payload_kb",
    }

    me = client.get("/api/models/v1/events?limit=10")
    assert me.status_code == 200
    mej = me.json()
    assert mej["version"] == "v1" and mej["count"] >= 1
    assert all(ev["model_version"] == "v1" for ev in mej["events"])
    assert client.get("/api/models/v999/events").status_code == 404
