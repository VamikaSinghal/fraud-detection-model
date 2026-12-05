"""Label-free daily monitoring, as `fraud_detection.monitor` does it, on each simulated day's traffic.

Each day the monitor compares that day's scores and features with a reference built on the validation split:
score PSI on `monitor.SCORE_EDGES`, a binomial z-test on the alert rate (share at or above the static threshold),
and PSI on every feature except the time index and cumulative history (`drift.EXPECTED_SHIFT`). The verdict uses
the repository's thresholds (warn above PSI 0.10, alert above PSI 0.25 or |z| > 3). The score reference is rebuilt
whenever the model is retrained, so a retrain resets what "normal" means; the feature reference never changes.

The engine records the verdict every day; alarm times (the first alert on or after each drift event) and the false
alarm rate (alert days before any event) are computed from that record.
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from fraud_detection import monitor
from fraud_detection.opsim.config import MonitorConfig


class Monitor:
    def __init__(self, cfg: MonitorConfig, feature_reference: dict, columns: list[str]):
        self.cfg = cfg
        self.features = [(columns.index(c), np.asarray(r["edges"]), np.asarray(r["hist"]))
                         for c, r in feature_reference.items() if c in columns]
        self.names = [c for c in feature_reference if c in columns]

    def check(self, X: np.ndarray, p: np.ndarray, score_reference: dict) -> dict:
        n = len(p)
        thr = score_reference["threshold"]
        ref_rate = score_reference["alert_rate"]
        alert_rate = float((p >= thr).mean()) if n else 0.0
        se = sqrt(ref_rate * (1 - ref_rate) / max(n, 1)) or 1e-9
        z = (alert_rate - ref_rate) / se
        score_psi = monitor._psi_from_hist(score_reference["score_hist"], monitor.score_hist(p))
        feat = np.array([monitor._psi_from_hist(h, np.histogram(X[:, j], edges)[0] / max(n, 1))
                         for j, edges, h in self.features]) if n else np.zeros(len(self.features))
        worst = int(np.argmax(feat)) if len(feat) else -1
        max_psi = float(feat[worst]) if len(feat) else 0.0
        c = self.cfg
        level = 0
        if score_psi > c.psi_alert or abs(z) > c.z_alert or max_psi > c.psi_alert:
            level = 2
        elif score_psi > c.psi_warn or max_psi > c.psi_warn:
            level = 1
        return {"verdict": ["ok", "warn", "alert"][level], "score_psi": float(score_psi), "alert_rate": alert_rate,
                "alert_z": float(z), "max_feature_psi": max_psi,
                "worst_feature": self.names[worst] if worst >= 0 else ""}
