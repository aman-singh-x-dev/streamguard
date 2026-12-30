from __future__ import annotations
import json
import pickle
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ml import FEATURES, evaluate_holdout, generate_baseline, score_event, train_detector

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DB_PATH = DATA / "streamguard.db"
DATA.mkdir(exist_ok=True)


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, timeout=15.0)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    with db() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS model_versions (
                version TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                contamination REAL NOT NULL,
                train_samples INTEGER NOT NULL,
                val_precision REAL NOT NULL,
                val_recall REAL NOT NULL,
                val_f1 REAL NOT NULL,
                checksum TEXT NOT NULL,
                confusion_json TEXT NOT NULL DEFAULT '{}',
                is_active INTEGER NOT NULL DEFAULT 0,
                artifact BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS baseline_window (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                model_version TEXT NOT NULL,
                payload TEXT NOT NULL,
                scoring TEXT NOT NULL,
                is_anomaly INTEGER NOT NULL
            );
            """
        )
        cols = {r["name"] for r in con.execute("PRAGMA table_info(model_versions)").fetchall()}
        if "confusion_json" not in cols:
            con.execute("ALTER TABLE model_versions ADD COLUMN confusion_json TEXT NOT NULL DEFAULT '{}'")
        cnt = con.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]
        if cnt == 0:
            _seed_initial(con)
        else:
            _backfill_missing_confusion(con)


def _backfill_missing_confusion(con: sqlite3.Connection) -> None:
    rows = con.execute(
        "SELECT version, rowid, artifact, confusion_json FROM model_versions"
    ).fetchall()
    for row in rows:
        raw = row["confusion_json"] or "{}"
        if raw != "{}":
            continue
        bundle = pickle.loads(row["artifact"])
        seed = 42 if row["version"] == "v1" else 42 + int(row["rowid"])
        metrics = evaluate_holdout(bundle["scaler"], bundle["clf"], seed=seed)
        con.execute(
            "UPDATE model_versions SET confusion_json=? WHERE version=?",
            (json.dumps(metrics["confusion"]), row["version"]),
        )


def _format_model_meta(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row)
    d.pop("artifact", None)
    raw_conf = d.pop("confusion_json", "{}") or "{}"
    try:
        confusion = json.loads(raw_conf)
    except json.JSONDecodeError:
        confusion = {}
    d["confusion"] = confusion
    checksum = str(d.get("checksum") or "")
    d["checksum_prefix"] = checksum[:12]
    return d


def _seed_initial(con: sqlite3.Connection) -> None:
    con.execute("DELETE FROM model_versions")
    con.execute("DELETE FROM baseline_window")
    con.execute("DELETE FROM events")
    baseline = generate_baseline(300, seed=42)
    for row in baseline:
        con.execute("INSERT INTO baseline_window(payload) VALUES(?)", (json.dumps(row),))

    trained = train_detector(baseline, contamination=0.04, n_estimators=120, seed=42)
    now = datetime.now(timezone.utc).isoformat()
    con.execute(
        """
        INSERT INTO model_versions(version, created_at, contamination, train_samples, val_precision, val_recall, val_f1, checksum, confusion_json, is_active, artifact)
        VALUES(?,?,?,?,?,?,?,?,?,1,?)
        """,
        (
            "v1",
            now,
            trained["contamination"],
            trained["train_samples"],
            trained["val_precision"],
            trained["val_recall"],
            trained["val_f1"],
            trained["checksum"],
            json.dumps(trained["confusion"]),
            trained["artifact"],
        ),
    )
    # Seed 45 normal events in live stream so PSI & charts start populated cleanly
    initial_live = generate_baseline(45, seed=77)
    for row in initial_live:
        sc = score_event(trained["artifact"], row)
        con.execute(
            "INSERT INTO events(ts, model_version, payload, scoring, is_anomaly) VALUES(?,?,?,?,?)",
            (now, "v1", json.dumps(row), json.dumps(sc), 1 if sc["is_anomaly"] else 0),
        )


def reset_system() -> dict[str, Any]:
    with db() as con:
        _seed_initial(con)
    return get_active_model_meta()


def get_active_model() -> dict[str, Any]:
    with db() as con:
        row = con.execute("SELECT * FROM model_versions WHERE is_active=1 LIMIT 1").fetchone()
        if not row:
            row = con.execute("SELECT * FROM model_versions ORDER BY rowid DESC LIMIT 1").fetchone()
        return dict(row)


def get_active_model_meta() -> dict[str, Any]:
    return _format_model_meta(get_active_model())


def list_model_versions() -> list[dict[str, Any]]:
    with db() as con:
        rows = con.execute(
            "SELECT version, created_at, contamination, train_samples, val_precision, val_recall, val_f1, checksum, confusion_json, is_active "
            "FROM model_versions ORDER BY rowid DESC"
        ).fetchall()
        return [_format_model_meta(r) for r in rows]


def get_baseline_rows() -> list[dict[str, float]]:
    with db() as con:
        rows = con.execute("SELECT payload FROM baseline_window ORDER BY id").fetchall()
        return [json.loads(r["payload"]) for r in rows]


def record_scored_event(model_version: str, event: dict[str, float], scoring: dict[str, Any]) -> dict[str, Any]:
    ts = datetime.now(timezone.utc).isoformat()
    with db() as con:
        cur = con.execute(
            "INSERT INTO events(ts, model_version, payload, scoring, is_anomaly) VALUES(?,?,?,?,?)",
            (ts, model_version, json.dumps(event), json.dumps(scoring), 1 if scoring["is_anomaly"] else 0),
        )
        eid = cur.lastrowid
    return {"id": eid, "ts": ts, "model_version": model_version, **event, **scoring}


def get_recent_events(limit: int = 80) -> list[dict[str, Any]]:
    with db() as con:
        rows = con.execute(
            "SELECT id, ts, model_version, payload, scoring FROM events ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        out = []
        for r in rows:
            p = json.loads(r["payload"])
            s = json.loads(r["scoring"])
            out.append({"id": r["id"], "ts": r["ts"], "model_version": r["model_version"], **p, **s})
        return out


def get_event_stats() -> dict[str, Any]:
    with db() as con:
        total = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        anomalies = con.execute("SELECT COUNT(*) FROM events WHERE is_anomaly=1").fetchone()[0]
    return {"total_events": total, "anomalies": anomalies}


def get_event_by_id(event_id: int) -> dict[str, Any] | None:
    """Fetch a single persisted telemetry event by primary key ID."""
    with db() as con:
        r = con.execute(
            "SELECT id, ts, model_version, payload, scoring FROM events WHERE id=?",
            (event_id,),
        ).fetchone()
        if not r:
            return None
        p = json.loads(r["payload"])
        s = json.loads(r["scoring"])
        return {"id": r["id"], "ts": r["ts"], "model_version": r["model_version"], **p, **s}


def clear_events() -> int:
    """Clear scored telemetry events while preserving baseline data and model registry."""
    with db() as con:
        cur = con.execute("DELETE FROM events")
        return cur.rowcount


def retrain_new_version(contamination: float = 0.04) -> dict[str, Any]:
    recent = get_recent_events(limit=120)
    baseline = get_baseline_rows()
    combined = baseline[-180:] + [{k: r[k] for k in FEATURES} for r in recent if not r["is_anomaly"]]
    if len(combined) < 50:
        combined = baseline

    versions = list_model_versions()
    next_num = len(versions) + 1
    new_ver = f"v{next_num}"
    trained = train_detector(combined, contamination=contamination, n_estimators=120, seed=42 + next_num)
    now = datetime.now(timezone.utc).isoformat()

    with db() as con:
        con.execute("UPDATE model_versions SET is_active=0")
        con.execute(
            """
            INSERT INTO model_versions(version, created_at, contamination, train_samples, val_precision, val_recall, val_f1, checksum, confusion_json, is_active, artifact)
            VALUES(?,?,?,?,?,?,?,?,?,1,?)
            """,
            (
                new_ver,
                now,
                trained["contamination"],
                trained["train_samples"],
                trained["val_precision"],
                trained["val_recall"],
                trained["val_f1"],
                trained["checksum"],
                json.dumps(trained["confusion"]),
                trained["artifact"],
            ),
        )
    return get_active_model_meta()


def activate_version(version: str) -> dict[str, Any] | None:
    with db() as con:
        found = con.execute("SELECT version FROM model_versions WHERE version=?", (version,)).fetchone()
        if not found:
            return None
        con.execute("UPDATE model_versions SET is_active=0")
        con.execute("UPDATE model_versions SET is_active=1 WHERE version=?", (version,))
    return get_active_model_meta()
