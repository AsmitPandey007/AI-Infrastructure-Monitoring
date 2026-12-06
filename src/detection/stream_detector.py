"""
Semantic Stream Anomaly Detector for Live Log Monitoring (Dashboard Tab 1).

Scores individual incoming microservice/server log lines strictly using
SentenceTransformer (`all-MiniLM-L6-v2`) embeddings and a 3-model ML ensemble
(Isolation Forest, K-Means, PCA Reconstruction Error) with zero keyword rules.
"""

import time
from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src.detection.threshold import calibrate_score
from src.ingestion.fault_injector import NORMAL_MESSAGES
from src.preprocessing.parser import parse_log_line
from src.preprocessing.vectorizer import LogVectorizer


def _build_baseline_texts() -> List[str]:
    """Construct sanitized normal baseline templates from expected healthy traffic."""
    sample_lines = [
        f"2026-11-17 12:00:00 [{lvl}] [{src}]: "
        f"{msg.format(user_id=101, order_id=50001, item_id=1001, block_id=100000001)}"
        for lvl, src, msg in NORMAL_MESSAGES
    ]
    sample_lines.append("2026-11-17 12:00:00 [INFO] [system-init]: Infrastructure log monitor initialized.")

    texts: List[str] = []
    for line in sample_lines:
        parsed = parse_log_line(line)
        texts.append(f"{parsed['level']} {parsed['source']} {parsed['template']}")
    return texts


class StreamAnomalyDetector:
    """ML-only semantic detector for single-line live server log streams."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", consensus_cutoff: float = 0.50):
        self.consensus_cutoff = float(consensus_cutoff)
        self.vectorizer = LogVectorizer(model_name=model_name, use_sentence_transformers=True)

        baseline_texts = _build_baseline_texts()
        X_norm = np.array(self.vectorizer.encode_batch(baseline_texts), dtype=np.float32)

        rng = np.random.default_rng(42)
        X_fit = np.vstack(
            [X_norm + rng.normal(0.0, 0.01, X_norm.shape) for _ in range(30)]
        ).astype(np.float32)

        self.iso = IsolationForest(n_estimators=100, contamination="auto", random_state=42).fit(X_fit)
        self.km = KMeans(n_clusters=len(X_norm), random_state=42, n_init="auto").fit(X_fit)
        self.pca = PCA(
            n_components=min(6, max(1, len(X_norm) - 1)),
            svd_solver="full",
            random_state=42,
        ).fit(X_fit)

        iso_fit = -self.iso.decision_function(X_fit)
        km_fit = self.km.transform(X_fit).min(axis=1)
        pca_fit = self._pca_mse(X_fit)

        # Calibrate thresholds strictly above the normal baseline manifold
        self.thresholds = {
            "isolation_forest": float(np.max(iso_fit) + max(0.03, 2.0 * float(np.std(iso_fit)))),
            "kmeans": float(np.max(km_fit) + max(0.20, 3.0 * float(np.std(km_fit)))),
            "pca_reconstruction": float(np.max(pca_fit) + max(0.0004, 3.0 * float(np.std(pca_fit)))),
        }
        self.mins = {
            "isolation_forest": float(np.min(iso_fit)),
            "kmeans": float(np.min(km_fit)),
            "pca_reconstruction": float(np.min(pca_fit)),
        }

    def _pca_mse(self, X: np.ndarray) -> np.ndarray:
        recon = self.pca.inverse_transform(self.pca.transform(X))
        return np.mean((X - recon) ** 2, axis=1)

    def score_line(self, raw_line: str, consensus_cutoff: Optional[float] = None) -> Dict:
        """Parse, vectorize, and score a single log line using the 3-model ML ensemble."""
        t0 = time.perf_counter()
        parsed = parse_log_line(raw_line)
        feature_text = f"{parsed['level']} {parsed['source']} {parsed['template']}"
        emb = np.array([self.vectorizer.encode_text(feature_text)], dtype=np.float32)

        iso_raw = float(-self.iso.decision_function(emb)[0])
        km_raw = float(self.km.transform(emb).min(axis=1)[0])
        pca_raw = float(self._pca_mse(emb)[0])

        iso_cal = float(calibrate_score(iso_raw, self.mins["isolation_forest"], self.thresholds["isolation_forest"]))
        km_cal = float(calibrate_score(km_raw, self.mins["kmeans"], self.thresholds["kmeans"]))
        pca_cal = float(calibrate_score(pca_raw, self.mins["pca_reconstruction"], self.thresholds["pca_reconstruction"]))

        iso_flag = iso_cal >= 0.50
        km_flag = km_cal >= 0.50
        pca_flag = pca_cal >= 0.50
        votes = int(iso_flag) + int(km_flag) + int(pca_flag)

        ensemble_score = float(np.median([iso_cal, km_cal, pca_cal]))
        cutoff = float(consensus_cutoff if consensus_cutoff is not None else self.consensus_cutoff)
        is_anomaly = bool(ensemble_score >= cutoff)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": round(ensemble_score, 4),
            "threshold_used": round(cutoff, 4),
            "votes": votes,
            "total_models": 3,
            "model_flags": {
                "isolation_forest": iso_flag,
                "kmeans": km_flag,
                "pca_reconstruction": pca_flag,
            },
            "model_scores": {
                "isolation_forest": round(iso_cal, 4),
                "kmeans": round(km_cal, 4),
                "pca_reconstruction": round(pca_cal, 4),
            },
            "latency_ms": round(elapsed_ms, 2),
        }
