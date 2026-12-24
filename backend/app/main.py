from __future__ import annotations
import asyncio
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from .drift import compute_drift_report
from .ml import FEATURES, generate_anomalies, generate_baseline, score_event
from .registry import (
    activate_version,
    get_active_model,
    get_active_model_meta,
    get_baseline_rows,
    get_event_stats,
    get_recent_events,
    init_db,
    list_model_versions,
    record_scored_event,
    reset_system,
    retrain_new_version,
)

ROOT = Path(__file__).resolve().parents[2]
FRONT = ROOT / "frontend"

app = FastAPI(
    title="StreamGuard MLOps",
    version="1.0.0",
    description="Real-time IsolationForest anomaly detection, PSI + KS drift monitoring, model registry, and Prometheus metrics",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
init_db()


class StreamStepRequest(BaseModel):
    count: int = 8
    mode: str = "normal"  # normal | anomaly | drift


class TelemetryEventInput(BaseModel):
    latency_ms: float
    amount_inr: float
    error_rate: float
    tx_velocity: float
    cpu_pct: float
    payload_kb: float


class RetrainRequest(BaseModel):
    contamination: float = 0.04


class RollbackRequest(BaseModel):
    version: str


class ConnectionManager:
    def __init__(self):
        self.clients: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.clients:
            self.clients.remove(ws)

    async def broadcast(self, payload: dict[str, Any]):
        dead: list[WebSocket] = []
        for ws in self.clients:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_manager = ConnectionManager()


def _build_overview() -> dict[str, Any]:
    active = get_active_model_meta()
    versions = list_model_versions()
    recent = get_recent_events(limit=60)
    baseline = get_baseline_rows()
    stats = get_event_stats()
    live_feats = [{f: float(r[f]) for f in FEATURES} for r in recent]
    drift = compute_drift_report(baseline, live_feats)
    avg_inf = round(sum(r.get("inference_ms", 0.0) for r in recent) / max(1, len(recent)), 3)
    return {
        "active_model": active,
        "versions": versions,
        "stats": {**stats, "avg_inference_ms": avg_inf},
        "drift": drift,
        "recent_events": recent,
    }


@app.get("/health")
def health():
    active = get_active_model_meta()
    return {"status": "ok", "active_version": active["version"], "val_f1": active["val_f1"]}


@app.get("/")
def root():
    return FileResponse(FRONT / "index.html")


@app.get("/api/overview")
def overview():
    return _build_overview()


@app.post("/api/score")
def score_single(event: TelemetryEventInput):
    active = get_active_model()
    data = event.model_dump()
    scoring = score_event(active["artifact"], data)
    saved = record_scored_event(active["version"], data, scoring)
    return saved


@app.post("/api/stream/step")
async def stream_step(payload: StreamStepRequest):
    count = max(1, min(40, payload.count))
    seed = int(time.time() * 1000) % 100000
    if payload.mode == "anomaly":
        raw_rows = generate_anomalies(count, seed=seed)
    elif payload.mode == "drift":
        raw_rows = generate_baseline(count, seed=seed, shift_sigma=2.4)
    else:
        raw_rows = generate_baseline(count, seed=seed, shift_sigma=0.0)

    active = get_active_model()
    scored_rows = []
    for row in raw_rows:
        sc = score_event(active["artifact"], row)
        saved = record_scored_event(active["version"], row, sc)
        scored_rows.append(saved)

    overview_data = _build_overview()
    await ws_manager.broadcast({"type": "batch", "events": scored_rows, "overview": overview_data})
    return {"generated": len(scored_rows), "mode": payload.mode, "events": scored_rows, "overview": overview_data}


@app.post("/api/model/retrain")
def model_retrain(payload: RetrainRequest):
    contam = min(0.25, max(0.01, payload.contamination))
    meta = retrain_new_version(contamination=contam)
    return {"status": "retrained", "active_model": meta, "overview": _build_overview()}


@app.post("/api/model/rollback")
def model_rollback(payload: RollbackRequest):
    meta = activate_version(payload.version.strip())
    if not meta:
        raise HTTPException(404, f"Model version '{payload.version}' not found")
    return {"status": "activated", "active_model": meta, "overview": _build_overview()}


@app.post("/api/demo/reset")
def demo_reset():
    meta = reset_system()
    return {"status": "reset", "active_model": meta, "overview": _build_overview()}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    ov = _build_overview()
    stats = ov["stats"]
    active = ov["active_model"]
    lines = [
        "# HELP streamguard_events_total Total scored telemetry events",
        "# TYPE streamguard_events_total counter",
        f"streamguard_events_total {stats['total_events']}",
        "# HELP streamguard_anomalies_total Total detected anomalies",
        "# TYPE streamguard_anomalies_total counter",
        f"streamguard_anomalies_total {stats['anomalies']}",
        "# HELP streamguard_inference_latency_ms_avg Average IsolationForest inference latency in ms",
        "# TYPE streamguard_inference_latency_ms_avg gauge",
        f"streamguard_inference_latency_ms_avg {stats['avg_inference_ms']}",
        "# HELP streamguard_active_model_f1 Holdout F1 score of active model version",
        "# TYPE streamguard_active_model_f1 gauge",
        f'streamguard_active_model_f1{{version="{active["version"]}"}} {active["val_f1"]}',
        "# HELP streamguard_feature_psi Population Stability Index per telemetry feature",
        "# TYPE streamguard_feature_psi gauge",
    ]
    for feat in ov["drift"].get("features", []):
        lines.append(f'streamguard_feature_psi{{feature="{feat["feature"]}"}} {feat["psi"]}')
    return "\n".join(lines) + "\n"


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "snapshot", "overview": _build_overview()})
        while True:
            await asyncio.sleep(25)
            await ws.send_json({"type": "heartbeat"})
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)
