"""
Prompt Engineering & Templates for Member 3 (LLM Reasoning Lead).

Translates Schema Contract A.2 (DetectionResult with log or block context window)
into a structured prompt for Groq LLM and enforces JSON output matching
Schema Contract A.3 (IncidentReport).
"""

from typing import List, Optional


SYSTEM_PROMPT = """You are an expert Principal Site Reliability Engineer (SRE) and Cloud Infrastructure Architect.
Your task is to analyze server logs or HDFS block event traces flagged by an automated machine learning anomaly detector and produce an actionable Incident Report.

You will be given:
1. A target log or block ID, anomaly score, and threshold.
2. A chronological context window or block event trace summary.
3. Optional hardware metrics (CPU/RAM).

Your diagnostic output MUST strictly follow this JSON object structure:
{
  "explanation": "A concise, technical, plain-English summary referencing the specific logs/events observed, explaining the root cause and why this pattern is anomalous.",
  "severity": "low" | "medium" | "high" | "critical",
  "recommended_actions": [
    "Specific command or action 1",
    "Specific command or action 2",
    "Specific command or action 3"
  ]
}

Severity Guidelines:
- "critical": Complete service outage, data corruption, OutOfMemoryError, disk/node death, unrecoverable block failures.
- "high": Cascade failures, connection pool exhaustion, writeBlock/receiveBlock exceptions, repeated timeouts.
- "medium": Elevated latency, replica re-routing, transient network reset, unusual block event counts.
- "low": Non-blocking anomaly, unexpected template drift, routine retry success.

Respond ONLY with a valid JSON object matching the schema above. Do not include markdown code blocks or commentary outside the JSON.
"""


def build_analysis_prompt(
    log_id: str,
    context_window: List[str],
    anomaly_score: float,
    threshold_used: float,
    metrics: Optional[dict] = None
) -> str:
    """Constructs the user prompt for the LLM using the incident context window."""
    formatted_context = (
        "\n".join(f"  {line}" for line in context_window)
        if context_window
        else "  (No surrounding context available)"
    )

    metrics_str = ""
    if metrics:
        metrics_str = (
            f"\nHardware Metrics at incident: CPU={metrics.get('cpu_percent', 'N/A')}%, "
            f"RAM={metrics.get('memory_percent', 'N/A')}%\n"
        )

    prompt = f"""[INCIDENT EVALUATION REQUEST]
Target ID: {log_id}
Detection Status: Flagged Anomaly (ML Ensemble Score >= Threshold)
Anomaly Deviation Score: {anomaly_score:.4f} (Threshold: {threshold_used:.4f})
{metrics_str}
Incident Context / Log Sequence:
{formatted_context}

Analyze this specific incident. Reference the observed services, events, or exceptions in your explanation, assess severity (critical/high/medium/low), and provide concrete remediation actions in JSON format.
"""
    return prompt
