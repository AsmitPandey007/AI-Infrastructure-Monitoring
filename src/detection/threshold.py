from typing import Union

import numpy as np
from sklearn.metrics import f1_score


def select_threshold(scores: Union[np.ndarray, list], percentile: float = 95.0) -> float:
    """Select a score threshold based on a percentile of reference scores."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("Scores array must be 1-dimensional.")
    if not (0 <= percentile <= 100):
        raise ValueError("Percentile must be between 0 and 100.")
    return float(np.percentile(arr, percentile))


def select_optimal_f1_threshold(
    val_scores: np.ndarray,
    y_val: np.ndarray,
    min_quantile: float = 0.80,
    max_quantile: float = 0.999,
    num_steps: int = 150,
) -> float:
    """Select the anomaly threshold on validation data maximizing F1-score.

    Never uses test labels. Falls back to the 97th normal percentile if the
    validation slice has fewer than two classes.
    """
    scores = np.asarray(val_scores, dtype=np.float64)
    labels = np.asarray(y_val, dtype=np.int32)
    if len(np.unique(labels)) < 2:
        return select_threshold(scores, percentile=97.0)

    candidates = np.unique(np.quantile(scores, np.linspace(min_quantile, max_quantile, num_steps)))
    best_f1 = -1.0
    best_thr = float(candidates[0])
    for thr in candidates:
        preds = (scores >= thr).astype(np.int32)
        f1 = float(f1_score(labels, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def calibrate_score(
    raw_scores: Union[np.ndarray, float],
    min_val: float,
    threshold: float,
) -> np.ndarray:
    """Map raw scores into [0.0, 1.0] so `raw_score == threshold` maps to 0.50.

    This guarantees:
      - `calibrated_score >= 0.50` iff `raw_score >= threshold`
      - `median(calibrated_scores) >= 0.50` iff at least 2 of 3 models agree
      - `consensus_cutoff` in config.json adjusts sensitivity continuously.
    """
    arr = np.asarray(raw_scores, dtype=np.float64)
    diff = float(threshold) - float(min_val)
    denom = diff if diff > 1e-15 else 1e-15
    scaled = 0.5 * (arr - float(min_val)) / denom
    return np.clip(scaled, 0.0, 1.0)
