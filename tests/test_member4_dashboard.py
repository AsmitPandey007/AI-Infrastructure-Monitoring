"""
Unit Tests for Member 4 (Integration & Dashboard Lead).

Verifies Schema Contract A.4 (FeedbackRecord), feedback persistence,
dynamic threshold adaptation, and pipeline integration.
"""

from pathlib import Path
import pytest
from src.schemas import FeedbackRecord
from src.dashboard.feedback import save_feedback, load_feedback, get_feedback_summary, adapt_threshold, persist_adapted_thresholds


def test_feedback_record_contract_a4(tmp_path):
    temp_file = tmp_path / "test_feedback.jsonl"
    record = save_feedback(
        log_id="log_0000409",
        verdict="confirmed",
        feedback_file=temp_file
    )

    assert isinstance(record, FeedbackRecord)
    assert record.log_id == "log_0000409"
    assert record.administrator_verdict == "confirmed"
    assert record.timestamp is not None
    assert temp_file.exists()


def test_feedback_summary_and_persistence(tmp_path):
    temp_file = tmp_path / "test_feedback.jsonl"
    save_feedback("log_1", "confirmed", feedback_file=temp_file)
    save_feedback("log_2", "dismissed", feedback_file=temp_file)
    save_feedback("log_3", "dismissed", feedback_file=temp_file)

    summary = get_feedback_summary(feedback_file=temp_file)
    assert summary["total"] == 3
    assert summary["confirmed"] == 1
    assert summary["dismissed"] == 2


def test_dynamic_threshold_adaptation():
    base = 0.50

    # Case 1: Multiple dismissals (false alarms) -> threshold increases to reduce noise
    dismissals = [
        FeedbackRecord(log_id=f"log_{i}", administrator_verdict="dismissed")
        for i in range(5)
    ]
    adapted_higher = adapt_threshold(base, feedback_records=dismissals, learning_rate=0.02)
    assert adapted_higher > base

    # Case 2: Multiple confirmations (real incidents) -> threshold stays sensitive
    confirmations = [
        FeedbackRecord(log_id=f"log_{i}", administrator_verdict="confirmed")
        for i in range(5)
    ]
    adapted_lower = adapt_threshold(base, feedback_records=confirmations, learning_rate=0.02)
    assert adapted_lower < base


def test_persist_adapted_thresholds(tmp_path):
    import json
    cfg_file = tmp_path / "test_config.json"
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump({"consensus_cutoff": 0.50}, f)

    fb_file = tmp_path / "feedback.jsonl"
    save_feedback("log_test", "dismissed", feedback_file=fb_file)

    new_cutoff = persist_adapted_thresholds(config_path=cfg_file, feedback_file=fb_file, learning_rate=0.05)
    assert new_cutoff is not None
    assert new_cutoff > 0.50

    with open(cfg_file, "r", encoding="utf-8") as f:
        saved_cfg = json.load(f)
    assert saved_cfg["consensus_cutoff"] == new_cutoff


def test_integration_pipeline_wiring():
    from src.detection.infer import detect
    from src.llm.diagnose import diagnose_anomaly

    # Test end-to-end integration: Member 2 detector -> Member 3 LLM -> Member 4 consumable
    results = detect(limit=50)
    assert len(results) == 50

    # Ensure Contract A.2 feeds cleanly into Contract A.3
    sample_anomaly = next((r for r in results if r.is_anomaly), None)
    if sample_anomaly:
        report = diagnose_anomaly(sample_anomaly)
        assert report.log_id == sample_anomaly.log_id
        assert report.severity in ["low", "medium", "high", "critical"]
        assert report.source in ["llm", "fallback"]
        assert len(report.recommended_actions) >= 1


def test_feedback_does_not_reaccumulate(tmp_path):
    import json

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"consensus_cutoff": 0.50}), encoding="utf-8")
    fb_file = tmp_path / "feedback.jsonl"

    save_feedback("blk_1", "dismissed", feedback_file=fb_file)
    c1 = persist_adapted_thresholds(config_path=cfg_file, feedback_file=fb_file, learning_rate=0.05)
    assert c1 == 0.55

    # Calling again without new feedback must NOT re-apply old feedback
    c2 = persist_adapted_thresholds(config_path=cfg_file, feedback_file=fb_file, learning_rate=0.05)
    assert c2 == 0.55

    # Adding one new dismissal should increment by exactly one step
    save_feedback("blk_2", "dismissed", feedback_file=fb_file)
    c3 = persist_adapted_thresholds(config_path=cfg_file, feedback_file=fb_file, learning_rate=0.05)
    assert c3 == 0.60

    saved_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert saved_cfg["feedback_processed_count"] == 2


def test_feedback_updates_infer_threshold(tmp_path):
    import json
    from src.detection.infer import CONFIG_PATH, detect

    cfg_data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg_data["consensus_cutoff"] = 0.50
    cfg_data.pop("feedback_processed_count", None)
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps(cfg_data), encoding="utf-8")

    fb_file = tmp_path / "fb.jsonl"
    for i in range(3):
        save_feedback(f"blk_fp_{i}", "dismissed", feedback_file=fb_file)

    new_cutoff = persist_adapted_thresholds(config_path=cfg_file, feedback_file=fb_file, learning_rate=0.10)
    assert new_cutoff == 0.80

    results = detect(limit=100, config_path=cfg_file)
    assert all(r.threshold_used == 0.80 for r in results)


def test_dashboard_reset_safety_blocks_arbitrary_files(tmp_path):
    from src.dashboard.helpers import (
        DEFAULT_LIVE_STREAM_LOG,
        is_allowed_reset_target,
        reset_stream_baseline,
    )

    arbitrary_file = tmp_path / "important_user_file.txt"
    arbitrary_file.write_text("DO_NOT_OVERWRITE", encoding="utf-8")

    # Preserve live_stream.log content around test
    orig_live = DEFAULT_LIVE_STREAM_LOG.read_text(encoding="utf-8") if DEFAULT_LIVE_STREAM_LOG.exists() else None
    try:
        assert is_allowed_reset_target(DEFAULT_LIVE_STREAM_LOG) is True
        assert is_allowed_reset_target(arbitrary_file) is False
        assert is_allowed_reset_target(Path(".env")) is False
        assert is_allowed_reset_target(Path("src/models/config.json")) is False

        ok, reset_paths, warning = reset_stream_baseline(active_file_path=arbitrary_file)
        assert ok is True
        assert arbitrary_file.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
        assert str(arbitrary_file.resolve()) not in reset_paths
        assert warning is not None and "restricted" in warning.lower()
    finally:
        if orig_live is not None:
            DEFAULT_LIVE_STREAM_LOG.write_text(orig_live, encoding="utf-8")


def test_dashboard_html_sanitization():
    from src.dashboard.helpers import sanitize_html_text

    payload = '<script>alert("xss")</script> & <b>tag</b>'
    escaped = sanitize_html_text(payload)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "&quot;xss&quot;" in escaped
    assert "&amp;" in escaped
    assert sanitize_html_text(None) == ""


def test_stream_ml_detector_pure_ml():
    from src.detection.stream_detector import StreamAnomalyDetector
    from src.ingestion.fault_injector import generate_log_event

    detector = StreamAnomalyDetector()

    # Normal baseline logs should pass
    for _ in range(5):
        norm_ev = generate_log_event(fault_type=None)
        res = detector.score_line(norm_ev["raw_text"])
        assert res["is_anomaly"] is False
        assert res["latency_ms"] >= 0.0

    # Fault scenarios A, B, C should be flagged by ML ensemble
    for f_type in ["A", "B", "C"]:
        fault_ev = generate_log_event(fault_type=f_type, fault_index=2)
        res = detector.score_line(fault_ev["raw_text"])
        assert res["is_anomaly"] is True
        assert res["votes"] >= 2

    # Unseen semantic fault without any legacy hardcoded keywords
    unseen_fault = (
        "2026-10-06T12:00:00+00:00 [FATAL] [storage-node]: "
        "Disk volume /dev/sda1 unmounted unexpectedly due to I/O hardware corruption"
    )
    res_unseen = detector.score_line(unseen_fault)
    assert res_unseen["is_anomaly"] is True


def test_app_py_audit_constraints():
    app_src = Path("src/dashboard/app.py").read_text(encoding="utf-8")
    assert "or any(k in" not in app_src
    assert "< 0.2ms" not in app_src
    assert '"2/3 Models"' not in app_src
    assert "Real-time HDFS Stream" not in app_src
    assert "@st.cache_resource" in app_src
    assert "@st.cache_data" in app_src
    assert "sanitize_html_text" in app_src

