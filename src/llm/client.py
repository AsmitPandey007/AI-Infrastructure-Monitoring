"""
Groq LLM Client & Reasoning Engine for Member 3.

Connects to the Groq Cloud API with structured JSON output (`response_format`),
explicitly logs and surfaces API errors, tracks diagnosis source ('llm' vs 'fallback'),
and provides a context-dependent heuristic fallback engine when offline or on API failure.
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

from src.llm.prompts import SYSTEM_PROMPT, build_analysis_prompt
from src.schemas import IncidentReport

logger = logging.getLogger(__name__)

_env_file = Path(__file__).resolve().parents[2] / ".env"
if _env_file.is_file():
    load_dotenv(dotenv_path=_env_file)

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False


class GroqIncidentReasoner:
    """LLM Incident Reasoning Engine powered by Groq API with context-aware fallback."""

    DEFAULT_MODEL = "llama-3.3-70b-versatile"
    FALLBACK_MODEL = "openai/gpt-oss-20b"
    SUPPORTED_MODELS = (
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "llama-3.1-8b-instant",
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
    ):
        self.api_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY")
        requested_model = model or os.environ.get("GROQ_MODEL") or self.DEFAULT_MODEL
        if requested_model not in self.SUPPORTED_MODELS:
            logger.warning(
                "Requested Groq model '%s' is not in verified supported list %s.",
                requested_model,
                self.SUPPORTED_MODELS,
            )
        self.model = requested_model
        self.temperature = temperature
        self._client = None
        self.last_error: Optional[str] = None

        if self.api_key and GROQ_AVAILABLE:
            try:
                self._client = Groq(api_key=self.api_key)
            except Exception as e:
                self.last_error = f"Groq client initialization failed: {type(e).__name__}: {e}"
                logger.error(self.last_error)
                self._client = None
        elif self.api_key and not GROQ_AVAILABLE:
            self.last_error = "groq package is not installed; using heuristic fallback."
            logger.warning(self.last_error)

    @property
    def is_connected(self) -> bool:
        """Returns True if a live Groq API client is configured."""
        return self._client is not None

    def diagnose(
        self,
        log_id: str,
        context_window: List[str],
        anomaly_score: float = 0.5,
        threshold_used: float = 0.5,
        metrics: Optional[dict] = None,
    ) -> IncidentReport:
        """Diagnoses an anomaly event using Groq LLM or context-aware fallback."""
        user_prompt = build_analysis_prompt(
            log_id=log_id,
            context_window=context_window,
            anomaly_score=anomaly_score,
            threshold_used=threshold_used,
            metrics=metrics,
        )

        self.last_error = None
        if self._client is not None:
            models_to_try = [self.model]
            if self.model != self.FALLBACK_MODEL:
                models_to_try.append(self.FALLBACK_MODEL)

            errors: List[str] = []
            for candidate_model in models_to_try:
                try:
                    return self._call_groq_api(log_id, user_prompt, model_name=candidate_model)
                except Exception as e:
                    err_msg = f"Groq API call failed (model={candidate_model}): {type(e).__name__}: {e}"
                    logger.warning(err_msg)
                    errors.append(err_msg)

            self.last_error = " | ".join(errors)
            logger.error("All Groq API attempts failed for %s; using fallback. Details: %s", log_id, self.last_error)

        return self._fallback_diagnosis(
            log_id=log_id,
            context_window=context_window,
            anomaly_score=anomaly_score,
            threshold_used=threshold_used,
            metrics=metrics,
            error_detail=self.last_error,
        )

    def _request_completion(self, model_name: str, user_prompt: str, use_json_mode: bool = True):
        kwargs = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": 600,
        }
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return self._client.chat.completions.create(**kwargs)

    def _call_groq_api(self, log_id: str, user_prompt: str, model_name: Optional[str] = None) -> IncidentReport:
        """Calls Groq Chat Completion with structured JSON output and parses Contract A.3."""
        active_model = model_name or self.model
        try:
            chat_completion = self._request_completion(active_model, user_prompt, use_json_mode=True)
        except Exception as e:
            if "response_format" in str(e).lower() or "json" in str(e).lower():
                logger.info("Model '%s' rejected response_format; retrying without JSON mode: %s", active_model, e)
                chat_completion = self._request_completion(active_model, user_prompt, use_json_mode=False)
            else:
                raise

        content = (chat_completion.choices[0].message.content or "").strip()
        data = self._extract_json(content)
        if not data or not isinstance(data.get("explanation"), str) or not data["explanation"].strip():
            raise ValueError(f"Groq response missing valid JSON 'explanation' field: {content[:200]!r}")

        raw_sev = str(data.get("severity", "medium")).lower()
        if "critical" in raw_sev:
            severity = "critical"
        elif "high" in raw_sev:
            severity = "high"
        elif "low" in raw_sev:
            severity = "low"
        else:
            severity = "medium"

        raw_actions = data.get("recommended_actions", [])
        if isinstance(raw_actions, list) and raw_actions:
            actions = [str(a).strip() for a in raw_actions if str(a).strip()]
        elif isinstance(raw_actions, str) and raw_actions.strip():
            actions = [raw_actions.strip()]
        else:
            actions = [
                f"Inspect correlated logs for {log_id} around the incident window.",
                "Verify service health, resource limits, and upstream dependencies.",
            ]

        return IncidentReport(
            log_id=log_id,
            explanation=data["explanation"].strip(),
            severity=severity,
            recommended_actions=actions,
            source="llm",
            model_used=active_model,
            error_detail=None,
            retrieved_context=None,
        )

    def _extract_json(self, text: str) -> dict:
        """Extracts JSON object from raw text or markdown blocks."""
        text = text.strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(1))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

        m = re.search(r"(\{.*\})", text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(1))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass

        return {}

    @staticmethod
    def _extract_context_signals(context_window: List[str]) -> Dict[str, object]:
        """Extract concrete incident signals (services, event IDs, error lines) from context."""
        services = []
        event_hits: List[Tuple[str, str]] = []
        error_lines: List[str] = []

        svc_pat = re.compile(r"\[([a-zA-Z0-9_.\-]+)\]:|dfs\.([A-Za-z0-9_$]+):")
        evt_pat = re.compile(r"\b(E\d{1,2})\s*\(x(\d+)\)")
        err_keywords = ("exception", "error", "critical", "fatal", "fail", "timed out", "timeout", "interrupted", "unreachable")

        for line in context_window:
            clean = line.strip()
            if not clean:
                continue
            for m in svc_pat.finditer(clean):
                svc = m.group(1) or m.group(2)
                if svc and svc not in ("INFO", "WARN", "ERROR", "CRITICAL") and svc not in services:
                    services.append(svc)
            em = evt_pat.search(clean)
            if em:
                event_hits.append((em.group(1), em.group(2)))
            if any(k in clean.lower() for k in err_keywords):
                error_lines.append(clean)

        return {
            "services": services,
            "event_hits": event_hits,
            "error_lines": error_lines,
        }

    def _fallback_diagnosis(
        self,
        log_id: str,
        context_window: List[str],
        anomaly_score: float,
        threshold_used: float = 0.5,
        metrics: Optional[dict] = None,
        error_detail: Optional[str] = None,
    ) -> IncidentReport:
        """Context-dependent offline heuristic fallback engine producing IncidentReport."""
        combined_text = " ".join(context_window).lower()
        signals = self._extract_context_signals(context_window)
        services_str = ", ".join(signals["services"]) if signals["services"] else "target service"
        events_summary = (
            ", ".join(f"{eid}x{cnt}" for eid, cnt in signals["event_hits"][:5])
            if signals["event_hits"]
            else ""
        )
        primary_line = (
            signals["error_lines"][0]
            if signals["error_lines"]
            else (context_window[len(context_window) // 2].strip() if context_window else "No context lines provided")
        )
        metrics_note = ""
        if metrics:
            metrics_note = (
                f" Observed host telemetry: CPU={metrics.get('cpu_percent', 'N/A')}%, "
                f"RAM={metrics.get('memory_percent', 'N/A')}%."
            )

        if "outofmemoryerror" in combined_text or "heap space" in combined_text:
            return IncidentReport(
                log_id=log_id,
                explanation=(
                    f"Critical JVM heap memory exhaustion on {services_str} (ID {log_id}, score {anomaly_score:.4f} >= {threshold_used:.4f}): "
                    f"worker threads failed during allocation ({primary_line[:140]}).{metrics_note}"
                ),
                severity="critical",
                recommended_actions=[
                    "Increase JVM heap allocation flags: -Xmx4g -Xms2g in service startup arguments.",
                    "Capture and inspect heap dump with: jmap -dump:live,format=b,file=heap.hprof <pid>",
                    f"Restart affected {services_str} instance and monitor GC pause duration.",
                ],
                source="fallback",
                model_used="heuristic_jvm_oom",
                error_detail=error_detail,
                retrieved_context=["Known Pattern: JVM_HEAP_EXHAUSTION_ERR"],
            )

        if "hikaripool" in combined_text or "connection checkout timed out" in combined_text or "pool exhausted" in combined_text:
            return IncidentReport(
                log_id=log_id,
                explanation=(
                    f"Database connection pool starvation in {services_str} (ID {log_id}, score {anomaly_score:.4f} >= {threshold_used:.4f}): "
                    f"threads timed out waiting for SQL connections ({primary_line[:140]}).{metrics_note}"
                ),
                severity="high",
                recommended_actions=[
                    "Increase HikariCP maximumPoolSize and inspect connection leakDetectionThreshold.",
                    "Check for long-running or locked SQL queries blocking active pool connections.",
                    "Verify PostgreSQL/MySQL max_connections headroom and downstream 504 timeouts.",
                ],
                source="fallback",
                model_used="heuristic_db_pool",
                error_detail=error_detail,
                retrieved_context=["Known Pattern: DB_CONNECTION_POOL_STARVATION"],
            )

        if "nullpointerexception" in combined_text or "http 500" in combined_text or "circuitbreaker" in combined_text or "circuit breaker" in combined_text:
            return IncidentReport(
                log_id=log_id,
                explanation=(
                    f"Cascading HTTP 500 / circuit-breaker fault involving {services_str} (ID {log_id}, score {anomaly_score:.4f} >= {threshold_used:.4f}): "
                    f"unhandled exception propagated to gateway ({primary_line[:140]}).{metrics_note}"
                ),
                severity="high",
                recommended_actions=[
                    f"Inspect stack traces in {services_str} logs for unhandled null references.",
                    "Check circuit breaker state and downstream health endpoint (/actuator/health).",
                    "Rate-limit retry storms and roll back recent deployment if error rate persists.",
                ],
                source="fallback",
                model_used="heuristic_http500_cascade",
                error_detail=error_detail,
                retrieved_context=["Known Pattern: UNHANDLED_RUNTIME_EXCEPTION"],
            )

        hdfs_error_markers = (
            "exception",
            "failed to transfer",
            "interrupted",
            "not found in volumemap",
            "timed out",
            "empty packet",
            "does not belong to any file",
        )
        if any(m in combined_text for m in hdfs_error_markers) and ("block" in combined_text or "dfs" in combined_text or log_id.startswith("blk_")):
            evt_clause = f" Observed event signature [{events_summary}]." if events_summary else ""
            return IncidentReport(
                log_id=log_id,
                explanation=(
                    f"HDFS block I/O or replication failure for {log_id} (score {anomaly_score:.4f} >= {threshold_used:.4f}): "
                    f"block trace contains explicit transfer/write error ({primary_line[:140]}).{evt_clause}{metrics_note}"
                ),
                severity="high",
                recommended_actions=[
                    f"Run `hdfs fsck -blocks -locations` for {log_id} to verify replica integrity.",
                    "Inspect DataNode PacketResponder and DataXceiver logs for network resets or disk errors.",
                    "Verify dfs.datanode.failed.volumes.tolerated and DataNode heartbeat latency.",
                ],
                source="fallback",
                model_used="heuristic_hdfs_io_error",
                error_detail=error_detail,
                retrieved_context=["Known Pattern: HDFS_BLOCK_IO_FAILURE"],
            )

        if "allocateblock" in combined_text or "dfs" in combined_text or "block" in combined_text or log_id.startswith("blk_"):
            evt_clause = f" Event profile: {events_summary}." if events_summary else ""
            return IncidentReport(
                log_id=log_id,
                explanation=(
                    f"HDFS block behavioral deviation detected for {log_id} on {services_str} "
                    f"(score {anomaly_score:.4f} vs threshold {threshold_used:.4f}).{evt_clause} "
                    f"Representative trace: {primary_line[:140]}.{metrics_note}"
                ),
                severity="medium",
                recommended_actions=[
                    f"Run `hdfs fsck /` and inspect block metadata for {log_id}.",
                    "Compare block event counts (E1-E29) against expected 3-replica write/delete lifecycle.",
                    "Review concurrent NameNode/DataNode pipeline activity around this block trace.",
                ],
                source="fallback",
                model_used="heuristic_hdfs_block_deviation",
                error_detail=error_detail,
                retrieved_context=["Known Pattern: HDFS_BLOCK_BEHAVIOR_DEVIATION"],
            )

        return IncidentReport(
            log_id=log_id,
            explanation=(
                f"Statistical anomaly flagged on {services_str} for {log_id} "
                f"(score {anomaly_score:.4f} >= threshold {threshold_used:.4f}). "
                f"Salient log evidence: {primary_line[:160]}.{metrics_note}"
            ),
            severity="medium" if anomaly_score < 0.8 else "high",
            recommended_actions=[
                f"Review full log sequence surrounding {log_id} on {services_str}.",
                "Verify host CPU, memory, and disk I/O utilization around the incident timestamp.",
            ],
            source="fallback",
            model_used="heuristic_statistical_context",
            error_detail=error_detail,
            retrieved_context=None,
        )
