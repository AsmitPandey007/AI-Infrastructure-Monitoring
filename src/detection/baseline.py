from pathlib import Path
from typing import Optional, Union

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Directory to store trained models
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def fit_block_scaler(features: np.ndarray, save_path: Optional[Path] = None) -> StandardScaler:
    """Fit a StandardScaler on log1p-transformed normal training block counts."""
    scaler = StandardScaler()
    scaler.fit(np.log1p(np.maximum(features, 0.0)))
    target = save_path or (MODEL_DIR / "block_scaler.joblib")
    joblib.dump(scaler, target)
    return scaler


def load_block_scaler(path: Optional[Path] = None) -> StandardScaler:
    """Load the persisted block feature StandardScaler."""
    target = path or (MODEL_DIR / "block_scaler.joblib")
    return joblib.load(target)


def transform_block_features(scaler: StandardScaler, features: np.ndarray) -> np.ndarray:
    """Apply log1p + StandardScaler transformation to block event-count features."""
    logged = np.log1p(np.maximum(features, 0.0))
    return scaler.transform(logged).astype(np.float32)


def train_isolation_forest(
    features: np.ndarray,
    contamination: Union[str, float] = "auto",
    n_estimators: int = 200,
    max_samples: Union[str, int] = 10000,
) -> IsolationForest:
    """Train an IsolationForest on normal training feature vectors.

    Using contamination='auto' avoids pinning the decision_function offset to a
    hardcoded quantile (which previously forced the 95th percentile threshold to 0.0).
    """
    eff_max_samples: Union[str, int] = (
        min(max_samples, len(features)) if isinstance(max_samples, int) else max_samples
    )
    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples=eff_max_samples,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(features)
    joblib.dump(iso, MODEL_DIR / "isolation_forest.joblib")
    return iso


def train_kmeans(features: np.ndarray, n_clusters: int = 16) -> KMeans:
    """Train a K-Means clustering model and record per-cluster normal radii.

    Distances are normalized by each cluster's 95th-percentile training radius so
    dense and sparse normal workload clusters are scored on a comparable scale.
    """
    eff_clusters = min(n_clusters, max(1, len(features)))
    kmeans = KMeans(n_clusters=eff_clusters, random_state=42, n_init="auto")
    kmeans.fit(features)

    train_dists = kmeans.transform(features)
    nearest_cluster = train_dists.argmin(axis=1)
    nearest_dist = train_dists[np.arange(len(features)), nearest_cluster]

    global_floor = max(float(np.median(nearest_dist)) * 0.25, 0.05)
    radii = np.full(eff_clusters, global_floor, dtype=np.float32)
    for cid in range(eff_clusters):
        mask = nearest_cluster == cid
        if np.any(mask):
            radii[cid] = max(float(np.percentile(nearest_dist[mask], 95)), global_floor)
    kmeans.cluster_radii_ = radii

    joblib.dump(kmeans, MODEL_DIR / "kmeans.joblib")
    return kmeans


def load_isolation_forest(path: Optional[Path] = None) -> IsolationForest:
    return joblib.load(path or (MODEL_DIR / "isolation_forest.joblib"))


def load_kmeans(path: Optional[Path] = None) -> KMeans:
    return joblib.load(path or (MODEL_DIR / "kmeans.joblib"))


def isolation_forest_score(model: IsolationForest, features: np.ndarray) -> np.ndarray:
    """Return anomaly scores from IsolationForest (higher = more anomalous)."""
    raw = model.decision_function(features)
    return -raw


def kmeans_score(model: KMeans, features: np.ndarray) -> np.ndarray:
    """Compute cluster-radius-normalized distance to the nearest centroid."""
    distances = model.transform(features)
    nearest_idx = distances.argmin(axis=1)
    nearest_dist = distances[np.arange(len(features)), nearest_idx]
    if hasattr(model, "cluster_radii_"):
        radii = np.maximum(model.cluster_radii_[nearest_idx], 1e-3)
        return nearest_dist / radii
    return nearest_dist
