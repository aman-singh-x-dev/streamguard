from __future__ import annotations
from typing import Any

import numpy as np
from scipy.stats import ks_2samp

from .ml import FEATURES


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int | None = None) -> float:
    """Population Stability Index using Laplace-smoothed training quantile bins."""
    if len(expected) < 10 or len(actual) < 5:
        return 0.0
    n_bins = bins or min(8, max(4, len(actual) // 15))
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    k = len(exp_counts)
    exp_pct = (exp_counts + 0.5) / (len(expected) + 0.5 * k)
    act_pct = (act_counts + 0.5) / (len(actual) + 0.5 * k)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 4)


def compute_drift_report(
    baseline_rows: list[dict[str, float]],
    live_rows: list[dict[str, float]],
) -> dict[str, Any]:
    """Compare live sliding telemetry window against baseline using quantile PSI and Bonferroni KS-test.

    Returns INSUFFICIENT_DATA when fewer than 15 live rows or 20 baseline rows are supplied.
    """
    if len(live_rows) < 15 or len(baseline_rows) < 20:
        return {
            "status": "INSUFFICIENT_DATA",
            "max_psi": 0.0,
            "drifted_features": 0,
            "window_size": len(live_rows),
            "baseline_size": len(baseline_rows),
            "features": [],
        }

    alpha = 0.05 / max(1, len(FEATURES))
    report_rows: list[dict[str, Any]] = []
    for feat in FEATURES:
        exp = np.array([float(r[feat]) for r in baseline_rows], dtype=np.float64)
        act = np.array([float(r[feat]) for r in live_rows], dtype=np.float64)
        psi = compute_psi(exp, act)
        ks_stat, ks_p = ks_2samp(exp, act)

        if psi >= 0.25 and ks_p < alpha:
            state = "CRITICAL_DRIFT"
        elif (psi >= 0.10 and ks_p < alpha) or psi >= 0.25:
            state = "WARNING"
        else:
            state = "HEALTHY"

        report_rows.append(
            {
                "feature": feat,
                "psi": psi,
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": round(float(ks_p), 5),
                "baseline_mean": round(float(np.mean(exp)), 3),
                "live_mean": round(float(np.mean(act)), 3),
                "status": state,
            }
        )

    max_psi = max(r["psi"] for r in report_rows)
    drifted = sum(1 for r in report_rows if r["status"] == "CRITICAL_DRIFT")
    warnings = sum(1 for r in report_rows if r["status"] == "WARNING")
    overall = "CRITICAL_DRIFT" if drifted > 0 else "WARNING" if warnings > 0 else "HEALTHY"

    return {
        "status": overall,
        "max_psi": round(max_psi, 4),
        "drifted_features": drifted,
        "window_size": len(live_rows),
        "baseline_size": len(baseline_rows),
        "features": report_rows,
    }
