import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from ..schemas import DetectionResult
from .baseline import (
    isolation_forest_score,
    kmeans_score,
    load_block_scaler,
    load_isolation_forest,
    load_kmeans,
    transform_block_features,
)
from .data_loader import (
    DEFAULT_DATA_PATH,
    build_block_logs_lookup,
    format_block_event_summary,
    group_logs_by_block,
    load_block_matrix,
    load_hdfs_templates,
)
from .pca_detector import load_pca_detector, pca_reconstruction_score
from .threshold import calibrate_score

warnings.filterwarnings("ignore")

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
CONFIG_PATH = MODEL_DIR / "config.json"
DEFAULT_TEST_SPLIT_PATH = DEFAULT_DATA_PATH / "hdfs_block_test.npz"


def _load_config(config_path: Optional[Path] = None) -> dict:
    path = config_path or CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Detection config not found at {path}. Run train.py first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def score_block_features(
    X_counts: np.ndarray,
    cfg: dict,
    iso=None,
    km=None,
    pca=None,
    scaler=None,
) -> Dict[str, np.ndarray]:
    """Score block event-count vectors across all models and compute calibrated ensemble scores."""
    scaler = scaler or load_block_scaler()
    iso = iso or load_isolation_forest()
    km = km or load_kmeans()
    pca = pca or load_pca_detector()

    X_scaled = transform_block_features(scaler, X_counts)
    thresholds = cfg["thresholds"]
    stats = cfg.get("stats", {})

    iso_raw = isolation_forest_score(iso, X_scaled)
    km_raw = kmeans_score(km, X_scaled)
    pca_raw = pca_reconstruction_score(pca, X_scaled)

    iso_cal = calibrate_score(
        iso_raw,
        stats.get("isolation_forest", {}).get("min", float(iso_raw.min())),
        thresholds["isolation_forest"],
    )
    km_cal = calibrate_score(
        km_raw,
        stats.get("kmeans", {}).get("min", float(km_raw.min())),
        thresholds["kmeans"],
    )
    pca_cal = calibrate_score(
        pca_raw,
        stats.get("pca_reconstruction", {}).get("min", float(pca_raw.min())),
        thresholds["pca_reconstruction"],
    )

    ensemble_cal = np.median(np.vstack([iso_cal, km_cal, pca_cal]), axis=0)

    return {
        "iso_raw": iso_raw,
        "km_raw": km_raw,
        "pca_raw": pca_raw,
        "iso_cal": iso_cal,
        "km_cal": km_cal,
        "pca_cal": pca_cal,
        "ensemble_cal": ensemble_cal,
    }


def _load_block_inputs(
    limit: Optional[int],
    source: str,
    raw_log_path: Optional[Union[str, Path]],
    test_split_path: Optional[Union[str, Path]],
) -> Tuple[List[str], np.ndarray, Dict[str, List[str]]]:
    if source == "raw_logs":
        block_ids, X_counts, block_logs = group_logs_by_block(raw_log_path=raw_log_path)
        if limit is not None and limit < len(block_ids):
            block_ids = block_ids[:limit]
            X_counts = X_counts[:limit]
        return block_ids, X_counts, block_logs

    split_path = Path(test_split_path) if test_split_path else DEFAULT_TEST_SPLIT_PATH
    if split_path.is_file():
        data = np.load(split_path, allow_pickle=True)
        X_counts = data["X_test"]
        block_ids = [str(b) for b in data["block_ids"]]
        if limit is not None and limit < len(block_ids):
            block_ids = block_ids[:limit]
            X_counts = X_counts[:limit]
    else:
        df, X_counts, _ = load_block_matrix(limit=limit)
        block_ids = df["BlockId"].astype(str).tolist()

    raw_lookup = build_block_logs_lookup()
    return block_ids, X_counts, raw_lookup


def detect_with_details(
    limit: Optional[int] = None,
    model_name: str = "ensemble",
    source: str = "test_split",
    raw_log_path: Optional[Union[str, Path]] = None,
    test_split_path: Optional[Union[str, Path]] = None,
    config_path: Optional[Path] = None,
) -> Tuple[List[DetectionResult], List[Dict]]:
    """Run block-level anomaly detection and return DetectionResults plus per-model vote metadata."""
    cfg = _load_config(config_path=config_path)
    consensus_cutoff = float(cfg.get("consensus_cutoff", 0.50))

    block_ids, X_counts, raw_lookup = _load_block_inputs(
        limit=limit,
        source=source,
        raw_log_path=raw_log_path,
        test_split_path=test_split_path,
    )
    if len(block_ids) == 0:
        return [], []

    scores = score_block_features(X_counts, cfg)
    templates_map = load_hdfs_templates()

    alias_map = {
        "autoencoder": "pca_reconstruction",
        "pca": "pca_reconstruction",
    }
    selected_model = alias_map.get(model_name, model_name)

    results: List[DetectionResult] = []
    details: List[Dict] = []

    for i, block_id in enumerate(block_ids):
        iso_flag = bool(scores["iso_cal"][i] >= 0.50)
        km_flag = bool(scores["km_cal"][i] >= 0.50)
        pca_flag = bool(scores["pca_cal"][i] >= 0.50)
        votes = int(iso_flag) + int(km_flag) + int(pca_flag)

        if selected_model == "isolation_forest":
            score = float(scores["iso_cal"][i])
            thr = consensus_cutoff
            is_anomaly = bool(score >= thr)
        elif selected_model == "kmeans":
            score = float(scores["km_cal"][i])
            thr = consensus_cutoff
            is_anomaly = bool(score >= thr)
        elif selected_model == "pca_reconstruction":
            score = float(scores["pca_cal"][i])
            thr = consensus_cutoff
            is_anomaly = bool(score >= thr)
        else:
            score = float(scores["ensemble_cal"][i])
            thr = consensus_cutoff
            is_anomaly = bool(score >= thr)

        context = raw_lookup.get(block_id)
        if not context:
            context = format_block_event_summary(block_id, X_counts[i], templates_map, max_events=5)

        results.append(
            DetectionResult(
                log_id=block_id,
                anomaly_score=round(score, 4),
                is_anomaly=is_anomaly,
                threshold_used=round(thr, 4),
                context_window=context,
            )
        )
        details.append(
            {
                "block_id": block_id,
                "votes": votes,
                "total_models": 3,
                "model_flags": {
                    "isolation_forest": iso_flag,
                    "kmeans": km_flag,
                    "pca_reconstruction": pca_flag,
                },
                "model_scores": {
                    "isolation_forest": round(float(scores["iso_cal"][i]), 4),
                    "kmeans": round(float(scores["km_cal"][i]), 4),
                    "pca_reconstruction": round(float(scores["pca_cal"][i]), 4),
                },
            }
        )

    return results, details


def detect(
    limit: Optional[int] = None,
    model_name: str = "ensemble",
    source: str = "test_split",
    raw_log_path: Optional[Union[str, Path]] = None,
    test_split_path: Optional[Union[str, Path]] = None,
    config_path: Optional[Path] = None,
) -> List[DetectionResult]:
    """Run block-level anomaly detection and return Contract A.2 DetectionResult objects."""
    results, _ = detect_with_details(
        limit=limit,
        model_name=model_name,
        source=source,
        raw_log_path=raw_log_path,
        test_split_path=test_split_path,
        config_path=config_path,
    )
    return results
