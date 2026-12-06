"""
PCA Reconstruction Error Anomaly Detector.

Fits Principal Component Analysis (PCA) on normal training features and uses
the Mean Squared Reconstruction Error (MSE) between the input vector and its
low-dimensional PCA projection as the anomaly score.
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.decomposition import PCA

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def train_pca_detector(features: np.ndarray, n_components: int = 12) -> PCA:
    """Fit a PCA reconstruction error model on normal training features."""
    n_features = features.shape[1]
    eff_components = max(1, min(n_components, n_features - 1, len(features) - 1))
    pca = PCA(n_components=eff_components, svd_solver="full", random_state=42)
    pca.fit(features)
    return pca


def save_pca_detector(model: PCA, path: Optional[Path] = None) -> Path:
    """Persist the trained PCA Reconstruction Error model using joblib."""
    target = path or (MODEL_DIR / "pca_reconstruction.joblib")
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target)
    return target


def load_pca_detector(path: Optional[Path] = None) -> PCA:
    """Load a previously saved PCA Reconstruction Error model."""
    target = path or (MODEL_DIR / "pca_reconstruction.joblib")
    return joblib.load(target)


def pca_reconstruction_score(model: PCA, features: np.ndarray) -> np.ndarray:
    """Compute MSE reconstruction error scores (higher = more anomalous)."""
    transformed = model.transform(features)
    recon = model.inverse_transform(transformed)
    return np.mean((features - recon) ** 2, axis=1)
