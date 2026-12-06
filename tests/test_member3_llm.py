"""
Unit & Integration Tests for Member 3 (LLM Reasoning Layer).

Verifies Schema Contract A.3 adherence, prompt formatting,
and deterministic fallback reasoning.
"""

import pytest
from src.schemas import DetectionResult, IncidentReport
from src.llm.prompts import build_analysis_prompt
from src.llm.client import GroqIncidentReasoner
from src.llm.diagnose import diagnose_anomaly, diagnose_batch


def test_prompt_formatting():
    context = [
        "2026-10-06T12:00:00Z [INFO] Service started",
        "2026-10-06T12:00:01Z [WARN] Memory elevated",
        ">> 2026-10-06T12:00:02Z [ERROR] java.lang.OutOfMemoryError",
        "2026-10-06T12:00:03Z [FATAL] Worker terminated",
        "2026-10-06T12:00:04Z [INFO] Restarting pod"
    ]
    prompt = build_analysis_prompt(
        log_id="test_log_001",
        context_window=context,
        anomaly_score=0.88,
        threshold_used=0.75,
        metrics={"cpu_percent": 85.0, "memory_percent": 98.5}
    )

    assert "test_log_001" in prompt
    assert "OutOfMemoryError" in prompt
    assert "98.5%" in prompt
    assert "0.8800" in prompt


def test_contract_a3_compliance_oom():
    reasoner = GroqIncidentReasoner(api_key=None)  # Uses offline deterministic engine
    context = [
        "10:00:00 [INFO] Request received",
        ">> 10:00:02 [ERROR] java.lang.OutOfMemoryError: Java heap space",
        "10:00:03 [CRITICAL] Thread died"
    ]

    report = reasoner.diagnose(
        log_id="log_oom_01",
        context_window=context,
        anomaly_score=0.92,
        threshold_used=0.75
    )

    assert isinstance(report, IncidentReport)
    assert report.log_id == "log_oom_01"
    assert report.severity == "critical"
    assert "heap" in report.explanation.lower() or "memory" in report.explanation.lower()
    assert len(report.recommended_actions) >= 1
    assert any("-Xmx" in action or "heap" in action.lower() for action in report.recommended_actions)

    # Validate JSON round-trip
    dumped = report.model_dump_json()
    validated = IncidentReport.model_validate_json(dumped)
    assert validated.log_id == report.log_id


def test_contract_a3_compliance_db_pool():
    reasoner = GroqIncidentReasoner(api_key=None)
    context = [
        ">> [ERROR] HikariPool-1 - Connection is not available, request timed out after 30000ms."
    ]

    report = reasoner.diagnose(
        log_id="log_db_01",
        context_window=context,
        anomaly_score=0.84,
        threshold_used=0.75
    )

    assert report.severity == "high"
    assert "database" in report.explanation.lower() or "connection" in report.explanation.lower()
    assert len(report.recommended_actions) >= 1


def test_diagnose_anomaly_from_contract_a2():
    # Simulate Member 2's Contract A.2 input
    detection = DetectionResult(
        log_id="log_0000409",
        anomaly_score=0.4400,
        is_anomaly=True,
        threshold_used=0.5263,
        context_window=[
            "081109 203531 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: blk_-2444...",
            ">> 081109 203531 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: blk_-1942...",
            "081109 203531 31 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: blk_4649..."
        ]
    )

    # Member 3 function call
    report = diagnose_anomaly(detection)

    assert isinstance(report, IncidentReport)
    assert report.log_id == "log_0000409"
    assert report.severity in ["low", "medium", "high", "critical"]
    assert len(report.recommended_actions) >= 1
    assert isinstance(report.explanation, str) and len(report.explanation) > 10


def test_diagnose_batch():
    results = [
        DetectionResult(log_id="log_1", anomaly_score=0.2, is_anomaly=False, threshold_used=0.5, context_window=[]),
        DetectionResult(log_id="log_2", anomaly_score=0.8, is_anomaly=True, threshold_used=0.5, context_window=[">> OutOfMemoryError"]),
        DetectionResult(log_id="log_3", anomaly_score=0.7, is_anomaly=True, threshold_used=0.5, context_window=[">> HikariPool timeout"])
    ]

    reports = diagnose_batch(results)
    # Only the 2 anomalies should be diagnosed
    assert len(reports) == 2
    assert reports[0].log_id == "log_2"
    assert reports[1].log_id == "log_3"


def test_fallback_differs_by_incident_context():
    reasoner = GroqIncidentReasoner(api_key="")
    rep1 = reasoner.diagnose(
        log_id="blk_100001",
        context_window=["[blk_100001] E7 (x2): writeBlock<*>received exception<*>"],
        anomaly_score=0.91,
        threshold_used=0.50,
    )
    rep2 = reasoner.diagnose(
        log_id="blk_200002",
        context_window=["[blk_200002] E22 (x3): BLOCK* NameSystem<*>allocateBlock:<*>"],
        anomaly_score=0.64,
        threshold_used=0.50,
    )
    assert rep1.source == "fallback"
    assert rep2.source == "fallback"
    assert rep1.explanation != rep2.explanation
    assert "blk_100001" in rep1.explanation
    assert "blk_200002" in rep2.explanation
    assert rep1.severity == "high"
    assert rep2.severity == "medium"


def test_groq_api_success_structured_json_and_source_llm():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    reasoner = GroqIncidentReasoner(api_key="")
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"explanation": "DataNode writeBlock failed due to socket timeout.", "severity": "high", "recommended_actions": ["Run hdfs fsck /"]}'
                )
            )
        ]
    )
    reasoner._client = mock_client

    report = reasoner.diagnose(
        log_id="blk_999",
        context_window=["writeBlock received exception"],
        anomaly_score=0.88,
        threshold_used=0.50,
    )

    assert report.source == "llm"
    assert report.model_used == reasoner.DEFAULT_MODEL
    assert report.error_detail is None
    assert report.severity == "high"
    assert "DataNode writeBlock" in report.explanation
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["response_format"] == {"type": "json_object"}


def test_groq_api_error_explicit_handling_and_fallback(caplog):
    from unittest.mock import MagicMock

    reasoner = GroqIncidentReasoner(api_key="")
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = RuntimeError("429 rate limit exceeded")
    reasoner._client = mock_client

    with caplog.at_level("WARNING"):
        report = reasoner.diagnose(
            log_id="blk_err_01",
            context_window=["[blk_err_01] E10 (x1): PacketResponder<*>Exception<*>"],
            anomaly_score=0.82,
            threshold_used=0.50,
        )

    assert report.source == "fallback"
    assert report.error_detail is not None
    assert "429 rate limit exceeded" in report.error_detail
    assert reasoner.last_error is not None
    assert "429 rate limit exceeded" in reasoner.last_error
    assert any("429 rate limit exceeded" in rec.message for rec in caplog.records)


def test_supported_groq_models_list():
    assert GroqIncidentReasoner.DEFAULT_MODEL in GroqIncidentReasoner.SUPPORTED_MODELS
    assert GroqIncidentReasoner.FALLBACK_MODEL in GroqIncidentReasoner.SUPPORTED_MODELS

