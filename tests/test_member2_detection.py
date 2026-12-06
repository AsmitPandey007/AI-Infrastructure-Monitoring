"""
Unit tests for Member 2 (ML Detection Lead) block-level pipeline.
Tests HDFS block-level feature generation, train/test separation, model evaluation,
Schema Contract A.2 compliance, and consensus_cutoff sensitivity.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from src.schemas import DetectionResult
from src.detection.data_loader import (
    group_logs_by_block,
    load_block_matrix,
    split_block_dataset,
)
from src.detection.evaluate import evaluate_models
from src.detection.infer import CONFIG_PATH, detect, detect_with_details


def test_hdfs_block_level_feature_generation():
    block_ids, X_counts, block_logs = group_logs_by_block("data/raw/hdfs_sample.log", max_lines=500)
    assert len(block_ids) > 0
    assert all(b.startswith("blk_") for b in block_ids)
    assert X_counts.shape == (len(block_ids), 29)
    assert np.all(X_counts >= 0)
    assert np.all(X_counts.sum(axis=1) > 0)
    assert all(len(block_logs[b]) > 0 for b in block_ids)

    df_mat, X_mat, y_mat = load_block_matrix(limit=500)
    assert len(df_mat) == 500
    assert X_mat.shape == (500, 29)
    assert set(np.unique(y_mat)).issubset({0, 1})


def test_train_test_separation_no_leakage():
    df_mat, X_mat, y_mat = load_block_matrix(limit=1000)
    splits = split_block_dataset(X_mat, y_mat, df_mat["BlockId"].to_numpy(), test_size=0.2, val_size=0.2, random_state=42)

    assert len(splits["y_test"]) == 200
    train_ids = set(splits["ids_fit"]) | set(splits["ids_val"])
    test_ids = set(splits["ids_test"])
    fit_ids = set(splits["ids_fit"])
    val_ids = set(splits["ids_val"])

    assert len(train_ids & test_ids) == 0, "Data leakage: train and test block IDs overlap"
    assert len(fit_ids & val_ids) == 0, "Fit and validation block IDs overlap"

    test_npz = Path("data/processed/hdfs_block_test.npz")
    assert test_npz.exists(), "Persisted unseen test split hdfs_block_test.npz not found"


def test_ml_model_evaluation_metrics():
    metrics = evaluate_models()
    expected_models = {
        "Isolation Forest (Baseline)",
        "PCA Reconstruction Error",
        "K-Means Clustering",
        "Ensemble (Majority Vote)",
    }
    assert set(metrics.keys()) == expected_models
    for name, m in metrics.items():
        assert 0.0 <= m["precision"] <= 100.0
        assert 0.0 <= m["recall"] <= 100.0
        assert 0.0 <= m["f1_score"] <= 100.0
        assert 0.0 <= m["accuracy"] <= 100.0
        assert 0.0 <= m["roc_auc"] <= 100.0
        cm = m["confusion_matrix"]
        assert len(cm) == 2 and len(cm[0]) == 2 and len(cm[1]) == 2
    assert metrics["Ensemble (Majority Vote)"]["f1_score"] > 80.0


def test_detection_contract_compliance():
    results = detect(limit=50)
    assert len(results) == 50

    for res in results:
        assert isinstance(res, DetectionResult)
        assert res.log_id.startswith("blk_")
        assert 0.0 <= res.anomaly_score <= 1.0
        assert 0.0 <= res.threshold_used <= 1.0
        assert isinstance(res.is_anomaly, bool)
        assert isinstance(res.context_window, list)
        assert len(res.context_window) >= 1


def test_detection_anomaly_rate_reasonable():
    results = detect(limit=500)
    anomalies = [r for r in results if r.is_anomaly]
    anomaly_rate = len(anomalies) / len(results)

    # Anomaly rate on unseen HDFS blocks should reflect ~2.9% real incidence, not 0% or 100%
    assert 0.0 < anomaly_rate < 0.25, f"Anomaly rate was {anomaly_rate * 100:.1f}%, expected 1-25%"


def test_detection_raw_log_grouping_and_context():
    results, details = detect_with_details(limit=20, source="raw_logs")
    assert len(results) == 20
    assert len(details) == 20
    for res, det in zip(results, details):
        assert res.log_id.startswith("blk_")
        assert len(res.context_window) >= 1
        assert det["total_models"] == 3
        assert 0 <= det["votes"] <= 3


def test_consensus_cutoff_used_in_infer(tmp_path):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        base_cfg = json.load(f)

    low_cfg = dict(base_cfg, consensus_cutoff=0.10)
    high_cfg = dict(base_cfg, consensus_cutoff=0.95)
    low_path = tmp_path / "low_cfg.json"
    high_path = tmp_path / "high_cfg.json"
    low_path.write_text(json.dumps(low_cfg), encoding="utf-8")
    high_path.write_text(json.dumps(high_cfg), encoding="utf-8")

    res_low = detect(limit=200, config_path=low_path)
    res_high = detect(limit=200, config_path=high_path)

    assert all(r.threshold_used == 0.10 for r in res_low)
    assert all(r.threshold_used == 0.95 for r in res_high)
    n_low = sum(1 for r in res_low if r.is_anomaly)
    n_high = sum(1 for r in res_high if r.is_anomaly)
    assert n_low >= n_high
