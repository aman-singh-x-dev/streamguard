from __future__ import annotations
import asyncio
import csv
import io
import math
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, field_validator

from .drift import compute_drift_report
from .ml import BASE_SPECS, FEATURES, generate_anomalies, generate_baseline, score_event
from .registry import (
    activate_version,
    clear_events,
    get_active_model,
    get_active_model_meta,
    get_baseline_rows,
    get_event_by_id,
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


def _sanitize_validation_value(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, dict):
        return {k: _sanitize_validation_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_validation_value(v) for v in val]
    return val


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": _sanitize_validation_value(exc.errors())},
    )


NonNegativeFiniteFloat = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]


class StreamStepRequest(BaseModel):
    count: int = Field(default=8, ge=1, le=40)
    mode: Literal["normal", "anomaly", "drift"] = "normal"


class TelemetryEventInput(BaseModel):
    latency_ms: NonNegativeFiniteFloat
    amount_inr: NonNegativeFiniteFloat
    error_rate: NonNegativeFiniteFloat
    tx_velocity: NonNegativeFiniteFloat
    cpu_pct: NonNegativeFiniteFloat
    payload_kb: NonNegativeFiniteFloat

    @field_validator("*", mode="after")
    @classmethod
    def check_finite_non_negative(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Metric must be a finite non-negative number")
        return value


class RetrainRequest(BaseModel):
    contamination: float = Field(default=0.04, ge=0.01, le=0.25, allow_inf_nan=False)

    @field_validator("contamination", mode="after")
    @classmethod
    def check_contamination(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Contamination must be finite")
        return value


class RollbackRequest(BaseModel):
    version: str = Field(..., min_length=1, max_length=32)


class BatchScoreRequest(BaseModel):
    events: list[TelemetryEventInput] = Field(..., min_length=1, max_length=50)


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
        for ws in list(self.clients):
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
    stats = get_event_stats()
    return {
        "status": "ok",
        "active_version": active["version"],
        "val_f1": active["val_f1"],
        "total_events": stats["total_events"],
        "anomalies": stats["anomalies"],
    }


@app.get("/api/stats")
def get_stats():
    """Return concise pipeline telemetry, anomaly rate, and registry counts."""
    stats = get_event_stats()
    active = get_active_model_meta()
    total = int(stats["total_events"])
    anomalies = int(stats["anomalies"])
    rate = round((anomalies / total) * 100.0, 2) if total > 0 else 0.0
    return {
        "total_events": total,
        "anomalies": anomalies,
        "anomaly_rate_pct": rate,
        "active_version": active["version"],
        "model_count": len(list_model_versions()),
        "baseline_size": len(get_baseline_rows()),
    }


@app.get("/api/drift")
def get_drift_snapshot(limit: int = 60):
    """Compute a live PSI and KS-test drift report against the baseline window."""
    safe_limit = max(10, min(200, limit))
    recent = get_recent_events(limit=safe_limit)
    baseline = get_baseline_rows()
    live_feats = [{f: float(r[f]) for f in FEATURES} for r in recent]
    return compute_drift_report(baseline, live_feats)


@app.get("/api/models")
def get_models():
    """List all registered model versions ordered newest-first."""
    versions = list_model_versions()
    return {"count": len(versions), "models": versions}


@app.get("/")
def root():
    return FileResponse(FRONT / "index.html")


@app.get("/api/overview")
def overview():
    return _build_overview()


def _score_and_record(event: TelemetryEventInput, active: dict[str, Any]) -> dict[str, Any]:
    """Score a validated telemetry payload against the active model and persist it."""
    data = event.model_dump()
    scoring = score_event(active["artifact"], data)
    return record_scored_event(active["version"], data, scoring)


@app.post("/api/score")
async def score_single(event: TelemetryEventInput):
    active = get_active_model()
    saved = _score_and_record(event, active)
    await ws_manager.broadcast({"type": "score", "event": saved, "overview": _build_overview()})
    return saved


@app.post("/api/score/batch")
async def score_batch(req: BatchScoreRequest):
    """Score a bounded batch of 1-50 telemetry events and broadcast the batch update."""
    active = get_active_model()
    scored_rows = [_score_and_record(event, active) for event in req.events]
    overview_data = _build_overview()
    await ws_manager.broadcast({"type": "batch", "events": scored_rows, "overview": overview_data})
    return {
        "scored": len(scored_rows),
        "anomalies": sum(1 for row in scored_rows if row["is_anomaly"]),
        "events": scored_rows,
        "overview": overview_data,
    }


@app.get("/api/events")
def list_events(verdict: str | None = None, limit: int = 50):
    """Fetch recent scored telemetry events, optionally filtered by ANOMALY or NORMAL verdict."""
    safe_limit = max(1, min(200, limit))
    verdict_filter = verdict.strip().upper() if verdict else None
    if verdict_filter and verdict_filter not in ("ANOMALY", "NORMAL"):
        raise HTTPException(400, "Invalid verdict filter. Use ANOMALY or NORMAL.")
    rows = get_recent_events(limit=200)
    if verdict_filter:
        rows = [r for r in rows if r.get("verdict") == verdict_filter]
    rows = rows[:safe_limit]
    return {"count": len(rows), "verdict": verdict_filter, "events": rows}


@app.get("/api/events/export.csv")
async def export_events_csv():
    """Download the most recent 200 scored telemetry events as CSV."""
    rows = get_recent_events(limit=200)
    buf = io.StringIO()
    writer = csv.writer(buf)
    cols = ["id", "ts", "model_version", "verdict", "risk_score", "top_feature", "top_zscore", *FEATURES, "inference_ms"]
    writer.writerow(cols)
    for row in rows:
        writer.writerow([row.get(col, "") for col in cols])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="streamguard_events.csv"'},
    )


@app.get("/api/events/{event_id}")
def get_single_event(event_id: int):
    """Fetch a single scored telemetry event and its feature Z-scores by ID."""
    row = get_event_by_id(event_id)
    if not row:
        raise HTTPException(404, f"Event {event_id} not found")
    return row


@app.delete("/api/events")
async def delete_all_events():
    """Clear scored telemetry events while preserving registered models and baseline."""
    removed = clear_events()
    overview_data = _build_overview()
    await ws_manager.broadcast({"type": "reset", "overview": overview_data})
    return {"status": "cleared", "removed": removed, "overview": overview_data}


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
async def model_retrain(payload: RetrainRequest):
    contam = min(0.25, max(0.01, payload.contamination))
    meta = retrain_new_version(contamination=contam)
    overview_data = _build_overview()
    await ws_manager.broadcast({"type": "retrain", "overview": overview_data})
    return {"status": "retrained", "active_model": meta, "overview": overview_data}


@app.post("/api/model/rollback")
async def model_rollback(payload: RollbackRequest):
    meta = activate_version(payload.version.strip())
    if not meta:
        raise HTTPException(404, f"Model version '{payload.version}' not found")
    overview_data = _build_overview()
    await ws_manager.broadcast({"type": "rollback", "overview": overview_data})
    return {"status": "activated", "active_model": meta, "overview": overview_data}


@app.get("/api/features")
def get_features():
    """Return monitored telemetry features and their baseline distribution specs."""
    return {
        "count": len(FEATURES),
        "features": [
            {
                "name": feat,
                "baseline_mean": BASE_SPECS[feat][0],
                "baseline_std": BASE_SPECS[feat][1],
                "floor": BASE_SPECS[feat][2],
            }
            for feat in FEATURES
        ],
    }


@app.get("/api/models/{version}/events")
def get_model_events(version: str, limit: int = 50):
    """Fetch recent scored telemetry events produced by a specific registered model version."""
    target = version.strip()
    if not any(m["version"] == target for m in list_model_versions()):
        raise HTTPException(404, f"Model version '{target}' not found")
    safe_limit = max(1, min(200, limit))
    rows = [r for r in get_recent_events(limit=200) if r.get("model_version") == target][:safe_limit]
    return {"version": target, "count": len(rows), "events": rows}


@app.get("/api/models/{version}")
def get_model_version(version: str):
    """Fetch metadata, checksum, and holdout confusion matrix for a single registered model version."""
    target = version.strip()
    for meta in list_model_versions():
        if meta["version"] == target:
            return meta
    raise HTTPException(404, f"Model version '{target}' not found")


@app.post("/api/demo/reset")
async def demo_reset():
    meta = reset_system()
    overview_data = _build_overview()
    await ws_manager.broadcast({"type": "reset", "overview": overview_data})
    return {"status": "reset", "active_model": meta, "overview": overview_data}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    ov = _build_overview()
    stats = ov["stats"]
    active = ov["active_model"]
    drift = ov["drift"]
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
        "# HELP streamguard_max_psi Maximum Population Stability Index across monitored features",
        "# TYPE streamguard_max_psi gauge",
        f"streamguard_max_psi {drift.get('max_psi', 0.0)}",
        "# HELP streamguard_feature_psi Population Stability Index per telemetry feature",
        "# TYPE streamguard_feature_psi gauge",
    ]
    for feat in drift.get("features", []):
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
