"""
Unit tests for Member 1 (Data & Preprocessing) pipeline.
Tests parsing, vectorization, fault generation, and Schema Contract A.1 adherence.
"""

import os
from pathlib import Path
import pytest

from src.ingestion.fault_injector import generate_log_event, FAULT_TEMPLATES
from src.preprocessing.parser import parse_log_line, sanitize_message
from src.preprocessing.vectorizer import LogVectorizer
from src.schemas import PreprocessedLogRecord


def test_hdfs_log_parsing():
    raw_hdfs = (
        "081109 203518 143 INFO dfs.DataNode$DataXceiver: "
        "Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010"
    )
    parsed = parse_log_line(raw_hdfs, line_idx=1)
    assert parsed["level"] == "INFO"
    assert "DataNode$DataXceiver" in parsed["source"]
    assert parsed["block_id"] == "blk_-1608999687919862906"
    assert "<BLOCK>" in parsed["template"]
    assert "<IP>" in parsed["template"]


def test_standard_log_parsing():
    raw_std = "2026-10-06T14:00:00Z [ERROR] [order-service]: java.lang.OutOfMemoryError: Java heap space"
    parsed = parse_log_line(raw_std, line_idx=2)
    assert parsed["format"] == "standard"
    assert parsed["level"] == "ERROR"
    assert parsed["source"] == "order-service"
    assert "OutOfMemoryError" in parsed["message"]


def test_standard_log_parsing_timezone_offsets():
    samples = [
        ("2026-10-06T09:55:32.321491+00:00 [ERROR] [order-service]: OutOfMemoryError", "ERROR", "order-service"),
        ("2026-10-06T09:55:32.123-05:30 [WARN] [inventory-service]: HikariPool timeout", "WARN", "inventory-service"),
        ("2026-11-17 12:00:00 [INFO] [system-init]: Infrastructure log monitor initialized.", "INFO", "system-init"),
    ]
    for idx, (line, exp_level, exp_source) in enumerate(samples):
        parsed = parse_log_line(line, line_idx=idx)
        assert parsed["format"] == "standard"
        assert parsed["level"] == exp_level
        assert parsed["source"] == exp_source
        if "T" in line.split(" ")[0]:
            assert parsed["timestamp"] == line.split(" ")[0]
        else:
            assert parsed["timestamp"] == "2026-11-17 12:00:00"


def test_fault_injector_logs_parsed_correctly():
    for f_type in [None, "A", "B", "C"]:
        event = generate_log_event(fault_type=f_type, fault_index=2)
        parsed = parse_log_line(event["raw_text"], line_idx=1)
        assert parsed["format"] == "standard"
        assert parsed["level"] == event["level"]
        assert parsed["source"] == event["source"]
        assert parsed["message"] == event["message"]
        assert "+00:00" in parsed["timestamp"]

    stream_file = Path("data/raw/synthetic_fault_stream.log")
    if stream_file.exists():
        with open(stream_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        assert len(lines) > 0
        for idx, line in enumerate(lines):
            parsed = parse_log_line(line, line_idx=idx)
            assert parsed["format"] == "standard", f"Failed to parse fault stream line as standard: {line}"


def test_fault_injector_scenarios():
    for f_type in ["A", "B", "C"]:
        event = generate_log_event(fault_type=f_type, fault_index=0)
        assert event["is_fault"] is True
        assert event["fault_type"] == f_type
        assert "cpu_percent" in event["metrics"]
        assert "memory_percent" in event["metrics"]
        assert 0.0 <= event["metrics"]["cpu_percent"] <= 100.0
        assert 0.0 <= event["metrics"]["memory_percent"] <= 100.0


def test_vectorizer_contract_compliance():
    vectorizer = LogVectorizer(use_sentence_transformers=False, vector_dim=64)
    record = vectorizer.create_preprocessed_record(
        log_id="log_0000001",
        timestamp="2026-10-06T14:00:00Z",
        raw_text="Verification succeeded for blk_123",
        source="datanode-1",
        text_to_embed="Verification succeeded for <BLOCK>",
        metrics={"cpu_percent": 12.5, "memory_percent": 45.0}
    )

    assert isinstance(record, PreprocessedLogRecord)
    assert record.log_id == "log_0000001"
    assert len(record.embedding) == 64
    assert record.metrics["cpu_percent"] == 12.5

    # Check Pydantic JSON serialization roundtrip
    json_str = record.model_dump_json()
    reconstructed = PreprocessedLogRecord.model_validate_json(json_str)
    assert reconstructed.log_id == record.log_id
    assert reconstructed.embedding == record.embedding


def test_sentence_transformer_error_handling():
    with pytest.raises(RuntimeError, match="Failed to initialize SentenceTransformer"):
        LogVectorizer(model_name="nonexistent-invalid-model-xyz-12345", use_sentence_transformers=True)


def test_sentence_transformer_initialization():
    vectorizer = LogVectorizer(model_name="all-MiniLM-L6-v2", use_sentence_transformers=True)
    assert vectorizer.model is not None
    assert vectorizer.use_sentence_transformers is True
    assert vectorizer.vector_dim == 384

    vec = vectorizer.encode_text("Receiving block <BLOCK> src: <IP> dest: <IP>")
    assert len(vec) == 384
    non_zero = sum(1 for x in vec if abs(x) > 1e-6)
    assert non_zero > 100, f"Expected dense SentenceTransformer embedding, got only {non_zero} non-zero dims"


def test_processed_dataset_exists_and_valid():
    npz_path = Path("data/processed/embeddings.npz")
    jsonl_path = Path("data/processed/preprocessed_logs.jsonl")

    assert npz_path.exists(), "embeddings.npz was not generated"
    assert jsonl_path.exists(), "preprocessed_logs.jsonl was not generated"
    assert npz_path.stat().st_size > 0
    assert jsonl_path.stat().st_size > 0

    import numpy as np
    data = np.load(npz_path)
    embs = data["embeddings"]
    assert embs.shape[1] == 384
    sample_non_zero = int((np.abs(embs[0]) > 1e-6).sum())
    assert sample_non_zero > 100, f"embeddings.npz appears to contain sparse hash vectors ({sample_non_zero} non-zero dims)"
