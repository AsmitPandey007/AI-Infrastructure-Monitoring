"""
Quantitative Model Evaluation Script (Block-Level, Unseen Test Split).
Part of Member 2 (ML Detection Lead) deliverables.

Evaluates all trained block-level detection models on the exact same unseen
20% test split (data/processed/hdfs_block_test.npz) and reports Precision,
Recall, F1-Score, Accuracy, ROC-AUC, and Confusion Matrix.
"""

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.detection.infer import DEFAULT_TEST_SPLIT_PATH, _load_config, score_block_features


def evaluate_models(
    test_npz_path: Optional[Union[str, Path]] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Dict]:
    """Evaluate all block-level models on the unseen held-out test dataset."""
    npz_path = Path(test_npz_path) if test_npz_path else DEFAULT_TEST_SPLIT_PATH
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"Unseen block test split not found at {npz_path}. Run `python -m src.detection.train` first."
        )

    data = np.load(npz_path, allow_pickle=True)
    X_test = data["X_test"]
    y_true = data["y_test"].astype(int)

    cfg = _load_config(config_path=config_path)
    thresholds = cfg["thresholds"]
    consensus_cutoff = float(cfg.get("consensus_cutoff", 0.50))

    scores = score_block_features(X_test, cfg)

    iso_pred = (scores["iso_raw"] >= thresholds["isolation_forest"]).astype(int)
    pca_pred = (scores["pca_raw"] >= thresholds["pca_reconstruction"]).astype(int)
    km_pred = (scores["km_raw"] >= thresholds["kmeans"]).astype(int)
    ens_pred = (scores["ensemble_cal"] >= consensus_cutoff).astype(int)

    models = {
        "Isolation Forest (Baseline)": (iso_pred, scores["iso_raw"]),
        "PCA Reconstruction Error": (pca_pred, scores["pca_raw"]),
        "K-Means Clustering": (km_pred, scores["km_raw"]),
        "Ensemble (Majority Vote)": (ens_pred, scores["ensemble_cal"]),
    }

    total = len(y_true)
    n_normal = int((y_true == 0).sum())
    n_anomaly = int((y_true == 1).sum())
    normal_pct = (n_normal / total * 100.0) if total else 0.0
    anomaly_pct = (n_anomaly / total * 100.0) if total else 0.0

    print("=" * 85)
    print("      AI-DRIVEN INFRASTRUCTURE MONITORING - BLOCK-LEVEL MODEL REPORT")
    print("=" * 85)
    print(
        f"Unseen Test Split: {total:,} blocks total | "
        f"{n_normal:,} Normal ({normal_pct:.1f}%) | {n_anomaly:,} Anomaly ({anomaly_pct:.1f}%)"
    )
    print("-" * 85)
    print(f"{'Model Name':<28} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8} | {'Accuracy':<8} | {'ROC-AUC':<8}")
    print("-" * 85)

    metrics_report: Dict[str, Dict] = {}
    for name, (pred, score_arr) in models.items():
        p = precision_score(y_true, pred, zero_division=0) * 100.0
        r = recall_score(y_true, pred, zero_division=0) * 100.0
        f1 = f1_score(y_true, pred, zero_division=0) * 100.0
        acc = accuracy_score(y_true, pred) * 100.0
        try:
            auc = roc_auc_score(y_true, score_arr) * 100.0
        except Exception:
            auc = 0.0
        cm = confusion_matrix(y_true, pred, labels=[0, 1])

        print(f"{name:<28} | {p:>8.2f}% | {r:>7.2f}% | {f1:>7.2f}% | {acc:>7.2f}% | {auc:>7.2f}%")
        print(
            f"   -> [Confusion Matrix] True Negatives: {cm[0,0]:,}, "
            f"False Positives: {cm[0,1]:,}, False Negatives: {cm[1,0]:,}, True Positives: {cm[1,1]:,}"
        )

        metrics_report[name] = {
            "precision": round(p, 2),
            "recall": round(r, 2),
            "f1_score": round(f1, 2),
            "accuracy": round(acc, 2),
            "roc_auc": round(auc, 2),
            "confusion_matrix": cm.tolist(),
        }

    print("=" * 85)
    return metrics_report


if __name__ == "__main__":
    evaluate_models()
