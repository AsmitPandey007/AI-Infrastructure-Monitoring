import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

from .baseline import (
    fit_block_scaler,
    isolation_forest_score,
    kmeans_score,
    train_isolation_forest,
    train_kmeans,
    transform_block_features,
)
from .data_loader import DEFAULT_DATA_PATH, load_block_matrix, split_block_dataset
from .pca_detector import pca_reconstruction_score, save_pca_detector, train_pca_detector
from .threshold import select_optimal_f1_threshold, select_threshold

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = MODEL_DIR / "config.json"
DEFAULT_TEST_SPLIT_PATH = DEFAULT_DATA_PATH / "hdfs_block_test.npz"


def _save_config(config: dict, path: Optional[Path] = None) -> None:
    target = path or CONFIG_PATH
    with open(target, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def train_all(
    matrix_path: Optional[Union[str, Path]] = None,
    limit: Optional[int] = None,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
    n_clusters: int = 16,
    pca_components: int = 12,
    iso_estimators: int = 200,
    iso_max_samples: int = 10000,
    threshold_mode: str = "val_f1",
    test_out_path: Optional[Union[str, Path]] = None,
) -> Dict:
    """Train block-level detection models without train/test data leakage.

    1. Loads block-level event occurrence counts (E1..E29) from Event_occurrence_matrix.csv.
    2. Creates a stratified 80/20 train/test split and saves the unseen 20% test split.
    3. Splits training data into fit and validation slices.
    4. Fits StandardScaler and all three models strictly on normal blocks from the fit slice.
    5. Selects per-model thresholds strictly on the validation slice (never test labels).
    """
    df_blocks, X, y = load_block_matrix(matrix_path=matrix_path, limit=limit, random_state=random_state)
    block_ids = df_blocks["BlockId"].to_numpy()

    splits = split_block_dataset(
        X=X,
        y=y,
        block_ids=block_ids,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

    # Save unseen test split for leak-free evaluation
    test_npz = Path(test_out_path) if test_out_path else DEFAULT_TEST_SPLIT_PATH
    test_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        test_npz,
        X_test=splits["X_test"],
        y_test=splits["y_test"],
        block_ids=splits["ids_test"],
    )

    # Fit scaler and models ONLY on normal blocks from the fit slice
    normal_mask = splits["y_fit"] == 0
    X_fit_normal = splits["X_fit"][normal_mask]
    if len(X_fit_normal) == 0:
        raise ValueError("No normal blocks available in the training fit split.")

    scaler = fit_block_scaler(X_fit_normal)
    X_fit_scaled = transform_block_features(scaler, X_fit_normal)
    X_val_scaled = transform_block_features(scaler, splits["X_val"])

    iso = train_isolation_forest(
        X_fit_scaled,
        contamination="auto",
        n_estimators=iso_estimators,
        max_samples=iso_max_samples,
    )
    kmeans = train_kmeans(X_fit_scaled, n_clusters=n_clusters)
    pca = train_pca_detector(X_fit_scaled, n_components=pca_components)
    save_pca_detector(pca, MODEL_DIR / "pca_reconstruction.joblib")

    # Compute scores on held-out validation slice for threshold calibration
    val_scores = {
        "isolation_forest": isolation_forest_score(iso, X_val_scaled),
        "kmeans": kmeans_score(kmeans, X_val_scaled),
        "pca_reconstruction": pca_reconstruction_score(pca, X_val_scaled),
    }

    y_val = splits["y_val"]
    thresholds = {}
    stats = {}
    for model_key, scores in val_scores.items():
        if threshold_mode == "percentile":
            val_norm_scores = scores[y_val == 0] if np.any(y_val == 0) else scores
            thr = select_threshold(val_norm_scores, percentile=97.0)
        else:
            thr = select_optimal_f1_threshold(scores, y_val)
        thresholds[model_key] = float(thr)
        stats[model_key] = {
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
            "mean": float(np.mean(scores)),
        }

    project_root = Path(__file__).resolve().parents[2]
    try:
        rel_test_path = str(test_npz.resolve().relative_to(project_root.resolve())).replace("\\", "/")
    except ValueError:
        rel_test_path = str(test_npz)

    config = {
        "pipeline_mode": "block_level",
        "feature_columns": [f"E{i}" for i in range(1, 30)],
        "thresholds": thresholds,
        "stats": stats,
        "consensus_cutoff": 0.50,
        "split_info": {
            "total_blocks": int(len(y)),
            "fit_normal_blocks": int(len(X_fit_normal)),
            "val_blocks": int(len(splits["y_val"])),
            "test_blocks": int(len(splits["y_test"])),
            "test_size": test_size,
            "val_size": val_size,
            "random_state": random_state,
            "test_split_path": rel_test_path,
        },
        "hyperparameters": {
            "n_clusters": n_clusters,
            "pca_n_components": int(pca.n_components_),
            "iso_estimators": iso_estimators,
            "iso_max_samples": iso_max_samples,
            "threshold_mode": threshold_mode,
        },
    }
    _save_config(config)
    print(f"[Train] Block-level training complete. Models and config saved to {MODEL_DIR}")
    print(f"[Train] Unseen test split ({len(splits['y_test']):,} blocks) saved to {test_npz}")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train block-level HDFS anomaly detection models")
    parser.add_argument("--matrix", type=str, default=None, help="Path to Event_occurrence_matrix.csv")
    parser.add_argument("--limit", type=int, default=None, help="Optional stratified subsample size for quick dev runs")
    parser.add_argument("--n-clusters", type=int, default=16)
    parser.add_argument("--pca-components", type=int, default=12)
    parser.add_argument("--threshold-mode", type=str, choices=["val_f1", "percentile"], default="val_f1")
    args = parser.parse_args()

    train_all(
        matrix_path=args.matrix,
        limit=args.limit,
        n_clusters=args.n_clusters,
        pca_components=args.pca_components,
        threshold_mode=args.threshold_mode,
    )
