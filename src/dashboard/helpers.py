"""
Dashboard Safety, Sanitization & Formatting Helpers (Member 4).

Provides HTML escaping against XSS/injection, safe allowlisted stream baseline
resetting, and dynamic consensus badge formatting.
"""

import html
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = (PROJECT_ROOT / "data" / "raw").resolve()
DEFAULT_LIVE_STREAM_LOG = (DATA_RAW_DIR / "live_stream.log").resolve()
ALLOWED_RESET_FILES = {
    DEFAULT_LIVE_STREAM_LOG,
    (DATA_RAW_DIR / "synthetic_fault_stream.log").resolve(),
}
BASELINE_LOG_LINE = "2026-11-17 12:00:00 [INFO] [system-init]: Infrastructure log monitor initialized.\n"


def sanitize_html_text(text: object) -> str:
    """Escape untrusted log, ID, or LLM strings before rendering inside HTML."""
    return html.escape("" if text is None else str(text), quote=True)


def is_allowed_reset_target(target_path: Path) -> bool:
    """Return True only if target_path resolves to a managed writable stream log file."""
    try:
        resolved = target_path.resolve()
    except Exception:
        return False
    return resolved in ALLOWED_RESET_FILES


def reset_stream_baseline(active_file_path: Optional[Path] = None) -> Tuple[bool, List[str], Optional[str]]:
    """Safely reset only allowlisted stream log files (never arbitrary user paths).

    Returns
    -------
    (success, reset_paths, warning_message)
    """
    DEFAULT_LIVE_STREAM_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_LIVE_STREAM_LOG, "w", encoding="utf-8") as f:
        f.write(BASELINE_LOG_LINE)

    reset_paths = [str(DEFAULT_LIVE_STREAM_LOG)]
    warning_msg: Optional[str] = None

    if active_file_path is not None:
        resolved_active = active_file_path.resolve()
        if resolved_active != DEFAULT_LIVE_STREAM_LOG:
            if is_allowed_reset_target(resolved_active):
                resolved_active.parent.mkdir(parents=True, exist_ok=True)
                with open(resolved_active, "w", encoding="utf-8") as f:
                    f.write(BASELINE_LOG_LINE)
                reset_paths.append(str(resolved_active))
            else:
                warning_msg = (
                    f"Skipped overwriting '{active_file_path}': reset is restricted to managed "
                    "stream logs (live_stream.log / synthetic_fault_stream.log)."
                )

    return True, reset_paths, warning_msg


def format_consensus_label(votes: int, total_models: int = 3) -> str:
    """Format actual model vote consensus string (e.g., '3/3 Models')."""
    return f"{int(votes)}/{int(total_models)} Models"


def format_model_breakdown(model_flags: Dict[str, bool]) -> str:
    """Format per-model vote breakdown for the incident inspection header."""
    names = [
        ("isolation_forest", "IsoForest"),
        ("kmeans", "K-Means"),
        ("pca_reconstruction", "PCA-Recon"),
    ]
    parts = [f"{label}: {'FLAG' if model_flags.get(key) else 'OK'}" for key, label in names]
    return " | ".join(parts)
