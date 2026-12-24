from __future__ import annotations
from functools import lru_cache
import hashlib
import pickle
import time
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

FEATURES = [
    "latency_ms",
    "amount_inr",
    "error_rate",
    "tx_velocity",
    "cpu_pct",
    "payload_kb",
]

BASE_SPECS = {
    "latency_ms": (82.0, 16.0, 15.0),
    "amount_inr": (2450.0, 680.0, 150.0),
    "error_rate": (0.012, 0.005, 0.0),
    "tx_velocity": (14.0, 3.8, 1.0),
    "cpu_pct": (42.0, 9.5, 8.0),
    "payload_kb": (18.5, 4.5, 2.0),
}


def generate_baseline(n: int = 300, seed: int = 42, shift_sigma: float = 0.0) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    for _ in range(n):
        item: dict[str, float] = {}
        for feat in FEATURES:
            mean, std, floor = BASE_SPECS[feat]
            shifted_mean = mean + shift_sigma * std
            val = float(rng.normal(shifted_mean, std))
            item[feat] = round(max(floor, val), 4)
        rows.append(item)
    return rows


def generate_anomalies(n: int = 30, seed: int = 99) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    for idx in range(n):
        base = {
            feat: round(max(BASE_SPECS[feat][2], float(rng.normal(BASE_SPECS[feat][0], BASE_SPECS[feat][1]))), 4)
            for feat in FEATURES
        }
        kind = idx % 3
        if kind == 0:  # High-value burst / velocity fraud spike
            base["amount_inr"] = round(float(rng.uniform(18000, 42000)), 2)
            base["tx_velocity"] = round(float(rng.uniform(45, 95)), 2)
        elif kind == 1:  # Service outage / tail latency spike
            base["latency_ms"] = round(float(rng.uniform(320, 920)), 2)
            base["error_rate"] = round(float(rng.uniform(0.18, 0.55)), 4)
            base["cpu_pct"] = round(float(rng.uniform(86, 99)), 2)
        else:  # Payload exfiltration / resource saturation
            base["payload_kb"] = round(float(rng.uniform(95, 240)), 2)
            base["cpu_pct"] = round(float(rng.uniform(82, 98)), 2)
        rows.append(base)
    return rows


def _to_matrix(rows: list[dict[str, float]]) -> np.ndarray:
    return np.array([[float(r[f]) for f in FEATURES] for r in rows], dtype=np.float64)


def evaluate_holdout(
    scaler: RobustScaler,
    clf: IsolationForest,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate trained pipeline on deterministic normal + anomaly holdout split."""
    val_normal = generate_baseline(120, seed=seed + 101)
    val_anom = generate_anomalies(30, seed=seed + 202)
    X_val = scaler.transform(_to_matrix(val_normal + val_anom))
    preds = (clf.predict(X_val) == -1).astype(int)
    truth = np.array([0] * len(val_normal) + [1] * len(val_anom))

    tp = int(np.sum((preds == 1) & (truth == 1)))
    fp = int(np.sum((preds == 1) & (truth == 0)))
    fn = int(np.sum((preds == 0) & (truth == 1)))
    tn = int(np.sum((preds == 0) & (truth == 0)))
    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    f1 = round((2 * precision * recall) / max(1e-9, precision + recall), 4)
    return {
        "val_precision": precision,
        "val_recall": recall,
        "val_f1": f1,
        "confusion": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "holdout_total": int(len(truth)),
        },
    }


def train_detector(
    train_rows: list[dict[str, float]],
    contamination: float = 0.04,
    n_estimators: int = 120,
    seed: int = 42,
) -> dict[str, Any]:
    X_train = _to_matrix(train_rows)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_train)

    clf = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed,
    )
    clf.fit(X_scaled)

    metrics = evaluate_holdout(scaler, clf, seed=seed)

    medians = scaler.center_.tolist()
    scales = [float(s) if float(s) > 1e-6 else 1.0 for s in scaler.scale_.tolist()]
    artifact_bytes = pickle.dumps({"scaler": scaler, "clf": clf, "medians": medians, "scales": scales})
    checksum = hashlib.sha256(artifact_bytes).hexdigest()

    return {
        "artifact": artifact_bytes,
        "checksum": checksum,
        "contamination": contamination,
        "train_samples": len(train_rows),
        "val_precision": metrics["val_precision"],
        "val_recall": metrics["val_recall"],
        "val_f1": metrics["val_f1"],
        "confusion": metrics["confusion"],
    }


@lru_cache(maxsize=8)
def _load_bundle(artifact_bytes: bytes) -> dict[str, Any]:
    return pickle.loads(artifact_bytes)


def score_event(artifact_bytes: bytes, event: dict[str, float]) -> dict[str, Any]:
    t0 = time.perf_counter()
    bundle = _load_bundle(artifact_bytes)
    scaler: RobustScaler = bundle["scaler"]
    clf: IsolationForest = bundle["clf"]
    medians = bundle["medians"]
    scales = bundle["scales"]

    vec = np.array([[float(event[f]) for f in FEATURES]], dtype=np.float64)
    vec_scaled = scaler.transform(vec)
    pred = int(clf.predict(vec_scaled)[0])
    # Positive risk score in [0, 1+], where decision_function < 0 is anomalous
    raw_df = float(clf.decision_function(vec_scaled)[0])
    risk_score = round(float(max(0.0, min(1.0, 0.5 - raw_df))), 4)

    z_scores = {
        feat: round(abs(float(event[feat]) - medians[idx]) / scales[idx], 3)
        for idx, feat in enumerate(FEATURES)
    }
    top_feat = max(z_scores, key=lambda k: z_scores[k])
    latency_ms = round((time.perf_counter() - t0) * 1000, 3)

    return {
        "is_anomaly": pred == -1,
        "verdict": "ANOMALY" if pred == -1 else "NORMAL",
        "risk_score": risk_score,
        "raw_decision": round(raw_df, 4),
        "top_feature": top_feat,
        "top_zscore": z_scores[top_feat],
        "feature_zscores": z_scores,
        "inference_ms": latency_ms,
    }
