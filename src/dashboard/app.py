"""
AI-Driven Infrastructure Monitoring and Intelligent Incident Recommendation System.
Enterprise Log Monitoring, Block-Level & Stream ML Anomaly Detection, and Root-Cause Remediation.
"""

import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psutil
import pandas as pd
import streamlit as st

from src.dashboard.feedback import (
    get_feedback_summary,
    persist_adapted_thresholds,
    save_feedback,
)
from src.dashboard.helpers import (
    DEFAULT_LIVE_STREAM_LOG,
    format_consensus_label,
    format_model_breakdown,
    reset_stream_baseline,
    sanitize_html_text,
)
from src.detection.infer import _load_config, detect_with_details
from src.detection.stream_detector import StreamAnomalyDetector
from src.ingestion.fault_injector import generate_log_event
from src.llm.diagnose import diagnose_anomaly
from src.schemas import DetectionResult

# Page Configuration
st.set_page_config(
    page_title="AI-Driven Infrastructure Monitoring System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_stream_detector() -> StreamAnomalyDetector:
    """Load and cache the SentenceTransformer + 3-model live stream detector."""
    return StreamAnomalyDetector()


@st.cache_data(ttl=60)
def get_cached_block_detections(limit: int, consensus_cutoff: float):
    """Run and cache block-level detections keyed by limit and active consensus_cutoff."""
    t0 = time.perf_counter()
    results, details = detect_with_details(limit=limit)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, details, elapsed_ms


# Enterprise Modern UI Styling
st.markdown(
    """
<style>
    .main { background-color: #0E1117; color: #E0E6ED; }
    .top-nav {
        background: linear-gradient(90deg, #131722 0%, #1A202C 100%);
        border: 1px solid #2D3748;
        border-radius: 10px;
        padding: 14px 24px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .brand-title {
        font-size: 22px;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    .status-pill {
        background-color: #064E3B;
        color: #34D399;
        font-size: 12px;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 600;
        border: 1px solid #059669;
    }
    .kpi-card {
        background: #181F2C;
        border: 1px solid #283347;
        border-radius: 8px;
        padding: 18px 20px;
        flex: 1;
    }
    .kpi-label { font-size: 13px; color: #8C9BAE; text-transform: uppercase; letter-spacing: 0.5px; font-weight: 600; }
    .kpi-value { font-size: 28px; font-weight: 700; color: #F8FAFC; margin-top: 6px; }
    .kpi-sub { font-size: 12px; color: #38BDF8; margin-top: 4px; }
    .badge-critical { background: #7F1D1D; color: #FCA5A5; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; border: 1px solid #EF4444; }
    .badge-high { background: #7C2D12; color: #FDBA74; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; border: 1px solid #F97316; }
    .badge-medium { background: #1E3A8A; color: #93C5FD; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; border: 1px solid #3B82F6; }
    .badge-low { background: #064E3B; color: #6EE7B7; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; border: 1px solid #10B981; }
    .log-row { padding: 8px 12px; font-family: 'JetBrains Mono', 'Courier New', monospace; font-size: 12.5px; border-radius: 6px; margin-bottom: 4px; }
    .log-normal { background: #1A2233; color: #94A3B8; }
    .log-anomaly { background: #3B1219; color: #FCA5A5; border-left: 4px solid #EF4444; font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)

# Top Navigation Bar
st.markdown(
    """
<div class="top-nav">
    <div class="brand-title">
        🛡️ <span>AI-Driven Infrastructure Monitoring & Intelligent Incident Recommendation System</span>
    </div>
    <div>
        <span class="status-pill">● AUTONOMOUS OBSERVER READY</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# Main Navigation Tabs
tab_observer, tab_audit = st.tabs([
    "⚡ Autonomous Live Log Stream Observer",
    "📋 Block-Level Incident Audit (HDFS Unseen Test Split)",
])

# -------------------------------------------------------------------
# TAB 1: AUTONOMOUS LIVE LOG STREAM OBSERVER (MICROSERVICE LOGS)
# -------------------------------------------------------------------
with tab_observer:
    st.markdown("### ⚡ Autonomous Live Service Log Observer")
    st.markdown(
        "Continuously monitors incoming service logs using **SentenceTransformer (`all-MiniLM-L6-v2`)** semantic embeddings "
        "and a **3-model ML ensemble** (Isolation Forest, K-Means, PCA Reconstruction Error), without keyword rules."
    )

    default_log_rel = "data/raw/live_stream.log"
    default_log_abs = DEFAULT_LIVE_STREAM_LOG
    default_log_abs.parent.mkdir(parents=True, exist_ok=True)
    if not default_log_abs.exists():
        reset_stream_baseline()

    col_src1, col_src2, col_src3 = st.columns([2, 1, 1])
    with col_src1:
        stream_mode = st.radio(
            "Telemetry Stream Source:",
            ["⚡ Live Production Cluster Stream (Simulated Service Emitter)", "📁 Tail Monitored Log File"],
            horizontal=True,
        )
        if "Tail Monitored" in stream_mode:
            target_path_input = st.text_input("Target Log File (Relative or Absolute):", value=default_log_rel)
            raw_path = Path(target_path_input)
            active_file_path = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path)
        else:
            active_file_path = default_log_abs

    with col_src2:
        poll_speed = st.select_slider(
            "Stream Speed / Polling Rate:",
            options=["Fast (150ms)", "Standard (300ms)", "Deliberate (600ms)"],
            value="Standard (300ms)",
        )
        sleep_interval = 0.15 if "Fast" in poll_speed else (0.30 if "Standard" in poll_speed else 0.60)

    with col_src3:
        sample_metrics = st.checkbox("Sample Live Hardware (CPU/RAM)", value=True)
        auto_inject = st.selectbox(
            "Inject Chaos / Fault Pattern:",
            [
                ("NONE", "None (Healthy Baseline Traffic)"),
                ("A", "💥 Fault A: Memory Leak / Out of Memory"),
                ("B", "💥 Fault B: Database Connection Starvation"),
                ("C", "💥 Fault C: Cascading HTTP 500 Outage"),
            ],
            format_func=lambda x: x[1],
        )[0]

    st.markdown("---")

    col_btn_start, col_btn_reset = st.columns([3, 1])
    with col_btn_start:
        start_monitor = st.button("▶ Start Live Service Stream & Observer", type="primary", use_container_width=True)
    with col_btn_reset:
        clear_btn = st.button("🧹 Reset Stream Baseline", use_container_width=True)

    if clear_btn:
        _, _, reset_warning = reset_stream_baseline(
            active_file_path if "Tail Monitored" in stream_mode else None
        )
        st.session_state["reset_confirmed"] = True
        st.session_state["reset_warning"] = reset_warning
        st.rerun()

    if st.session_state.get("reset_confirmed"):
        st.success("🧹 **Stream Baseline Reset Successfully!** Managed stream log reset to healthy baseline.")
        if st.session_state.get("reset_warning"):
            st.warning(st.session_state["reset_warning"])
        st.markdown(
            "<div class='log-row log-normal'>🟢 <b>[CLEAN BASELINE ON DISK]</b> "
            "2026-11-17 12:00:00 [INFO] [system-init]: Infrastructure log monitor initialized.</div>",
            unsafe_allow_html=True,
        )
        st.session_state["reset_confirmed"] = False
        st.session_state["reset_warning"] = None

    if start_monitor:
        st.markdown("#### 🔴 Live Telemetry & Log Stream Active")

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            live_cpu_ph = st.empty()
        with col_g2:
            live_ram_ph = st.empty()

        stream_ph = st.empty()
        alert_ph = st.empty()

        with st.spinner("Loading cached SentenceTransformer & stream ML ensemble..."):
            stream_detector = get_stream_detector()
            cfg = _load_config()
            consensus_cutoff = float(cfg.get("consensus_cutoff", 0.50))

        if "Tail Monitored" in stream_mode and active_file_path.exists():
            with open(active_file_path, "r", encoding="utf-8", errors="ignore") as f:
                initial_lines = [l.strip() for l in f.readlines() if l.strip()]
            seen_count = len(initial_lines)
            recent_entries = []
            for ln in initial_lines[-5:]:
                p = stream_detector.score_line(ln, consensus_cutoff=consensus_cutoff)
                recent_entries.append({"text": ln, **p})
        else:
            seen_count = 0
            recent_entries = []

        anomaly_detected = False
        target_incident = None

        progress_bar = st.progress(0)
        total_ticks = 15

        for tick in range(total_ticks):
            progress_bar.progress((tick + 1) / total_ticks)

            cpu_now = psutil.cpu_percent()
            ram_now = psutil.virtual_memory().percent
            live_cpu_ph.metric("Host CPU Utilization", f"{cpu_now:.1f}%")
            live_ram_ph.metric("Host RAM Allocation", f"{ram_now:.1f}%")

            new_events = []
            if "Live Production Cluster" in stream_mode:
                if auto_inject != "NONE" and 5 <= tick < 10:
                    ev = generate_log_event(fault_type=auto_inject, fault_index=tick - 5)
                else:
                    ev = generate_log_event()
                curr_line = ev["raw_text"]
                with open(default_log_abs, "a", encoding="utf-8") as f:
                    f.write(f"{curr_line}\n")
                new_events.append(curr_line)
            else:
                if active_file_path.exists():
                    with open(active_file_path, "r", encoding="utf-8", errors="ignore") as f:
                        current_file_lines = [l.strip() for l in f.readlines() if l.strip()]
                    if len(current_file_lines) > seen_count:
                        new_events = current_file_lines[seen_count:]
                        seen_count = len(current_file_lines)

            for curr_line in new_events:
                pred = stream_detector.score_line(curr_line, consensus_cutoff=consensus_cutoff)
                recent_entries.append({"text": curr_line, **pred})

                if pred["is_anomaly"] and not anomaly_detected:
                    anomaly_detected = True
                    target_incident = {
                        "line": curr_line,
                        "context": [e["text"] for e in recent_entries[-5:]],
                        "score": pred["anomaly_score"],
                        "threshold": pred["threshold_used"],
                        "votes": pred["votes"],
                        "total_models": pred["total_models"],
                        "model_flags": pred["model_flags"],
                        "latency_ms": pred["latency_ms"],
                        "metrics": {"cpu_percent": cpu_now, "memory_percent": ram_now} if sample_metrics else None,
                    }

            rendered = []
            for entry in recent_entries[-8:]:
                safe_line = sanitize_html_text(entry["text"])
                consensus_txt = sanitize_html_text(format_consensus_label(entry["votes"], entry["total_models"]))
                if entry["is_anomaly"]:
                    rendered.append(
                        f"<div class='log-row log-anomaly'>🚨 <b>[ML ANOMALY · {consensus_txt} · "
                        f"{entry['latency_ms']:.2f}ms]</b> {safe_line}</div>"
                    )
                else:
                    rendered.append(
                        f"<div class='log-row log-normal'>🟢 [{consensus_txt} · {entry['latency_ms']:.2f}ms] {safe_line}</div>"
                    )

            if "Tail Monitored" in stream_mode and not new_events and tick > 0:
                rendered.append(
                    "<div class='log-row' style='background:#111827;color:#6B7280;font-style:italic;'>"
                    "⏳ [OBSERVER IDLE] Waiting for external service to append new events...</div>"
                )

            stream_ph.markdown("".join(rendered), unsafe_allow_html=True)
            time.sleep(sleep_interval)

        if anomaly_detected and target_incident:
            with alert_ph.container():
                st.markdown("---")
                consensus_label = format_consensus_label(target_incident["votes"], target_incident["total_models"])
                breakdown = format_model_breakdown(target_incident["model_flags"])
                st.error(
                    f"🚨 **ANOMALY FLAGGED BY ML ENSEMBLE ({consensus_label} · {breakdown} · "
                    f"Measured: {target_incident['latency_ms']:.2f}ms)**"
                )

                det_res = DetectionResult(
                    log_id=f"live_{int(time.time())}",
                    anomaly_score=round(target_incident["score"], 4),
                    is_anomaly=True,
                    threshold_used=round(target_incident["threshold"], 4),
                    context_window=target_incident["context"],
                )

                with st.spinner("AI Engine generating diagnosis & remediation playbook..."):
                    report = diagnose_anomaly(det_res, metrics=target_incident["metrics"])

                col_res1, col_res2 = st.columns([1, 2])
                with col_res1:
                    st.markdown("**Intercepted Log Event:**")
                    st.code(target_incident["line"], language="text")
                    badge_class = f"badge-{report.severity}"
                    source_badge = "LIVE GROQ LLM" if report.source == "llm" else "OFFLINE HEURISTIC FALLBACK"
                    st.markdown(
                        f"**Assessed Severity:** <span class='{badge_class}'>{sanitize_html_text(report.severity.upper())}</span> "
                        f"<span class='badge-medium'>{sanitize_html_text(source_badge)}</span>",
                        unsafe_allow_html=True,
                    )

                with col_res2:
                    st.markdown("#### 🤖 Root-Cause Analysis")
                    st.info(report.explanation)
                    if report.error_detail:
                        st.warning(f"Groq API error (fell back to heuristic): {report.error_detail}")

                    st.markdown("#### 🛠️ Remediation Commands")
                    for act in report.recommended_actions:
                        st.code(act, language="bash")
        else:
            st.success("Monitoring session completed. All observed logs conformed to the ML normal baseline.")

# -------------------------------------------------------------------
# TAB 2: BLOCK-LEVEL INCIDENT QUEUE & AUDIT (UNSEEN HDFS TEST SPLIT)
# -------------------------------------------------------------------
with tab_audit:
    cfg = _load_config()
    active_cutoff = float(cfg.get("consensus_cutoff", 0.50))

    all_detections, all_details, batch_elapsed_ms = get_cached_block_detections(1000, active_cutoff)
    paired_anomalies = [
        (det_res, det_meta)
        for det_res, det_meta in zip(all_detections, all_details)
        if det_res.is_anomaly
    ]
    fb_summary = get_feedback_summary()
    per_block_ms = batch_elapsed_ms / max(1, len(all_detections))

    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        st.markdown(
            f"""
        <div class="kpi-card">
            <div class="kpi-label">Evaluated HDFS Blocks</div>
            <div class="kpi-value">{len(all_detections):,}</div>
            <div class="kpi-sub">Unseen 20% Block Test Split</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with col_kpi2:
        st.markdown(
            f"""
        <div class="kpi-card">
            <div class="kpi-label">Flagged Block Incidents</div>
            <div class="kpi-value">{len(paired_anomalies)}</div>
            <div class="kpi-sub">{len(paired_anomalies)/max(1, len(all_detections))*100:.1f}% block anomaly rate (cutoff {active_cutoff:.2f})</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with col_kpi3:
        st.markdown(
            f"""
        <div class="kpi-card">
            <div class="kpi-label">Measured Batch Scoring</div>
            <div class="kpi-value">{batch_elapsed_ms:.1f} ms</div>
            <div class="kpi-sub">{per_block_ms:.3f} ms/block (3-Model Ensemble)</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with col_kpi4:
        st.markdown(
            f"""
        <div class="kpi-card">
            <div class="kpi-label">Admin Triage Actions</div>
            <div class="kpi-value">{fb_summary['total']}</div>
            <div class="kpi-sub">{fb_summary['confirmed']} Confirmed | {fb_summary['dismissed']} Suppressed</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    if not paired_anomalies:
        st.info(
            f"No blocks exceeded the current ensemble consensus cutoff ({active_cutoff:.4f}) in this slice."
        )
    else:
        col_queue, col_investigation = st.columns([1, 2])

        with col_queue:
            st.markdown("#### 🚨 Flagged Block Incident Queue")
            paired_anomalies.sort(key=lambda pair: pair[0].anomaly_score, reverse=True)

            search_filter = st.text_input("🔍 Filter by Block ID:", placeholder="e.g. blk_-3544583", key="search_block_id")
            filtered_pairs = (
                [(r, d) for r, d in paired_anomalies if search_filter.lower() in r.log_id.lower()]
                if search_filter
                else paired_anomalies
            )

            df_preview = pd.DataFrame(
                [
                    {
                        "Block ID": r.log_id,
                        "Score": f"{r.anomaly_score:.2f}",
                        "Consensus": format_consensus_label(d["votes"], d["total_models"]),
                        "Models": format_model_breakdown(d["model_flags"]),
                    }
                    for r, d in filtered_pairs
                ]
            )

            st.caption(f"Showing {len(filtered_pairs)} flagged block incidents. **Click any row to inspect:**")
            selection_event = st.dataframe(
                df_preview,
                use_container_width=True,
                height=460,
                selection_mode="single-row",
                on_select="rerun",
            )

            selected_row_indices = selection_event.selection.rows if selection_event else []
            if selected_row_indices and selected_row_indices[0] < len(filtered_pairs):
                active_anomaly, active_detail = filtered_pairs[selected_row_indices[0]]
            elif filtered_pairs:
                active_anomaly, active_detail = filtered_pairs[0]
            else:
                active_anomaly, active_detail = paired_anomalies[0]

        with col_investigation:
            safe_block_id = sanitize_html_text(active_anomaly.log_id)
            consensus_badge = sanitize_html_text(
                format_consensus_label(active_detail["votes"], active_detail["total_models"])
            )
            breakdown_txt = sanitize_html_text(format_model_breakdown(active_detail["model_flags"]))

            st.markdown(
                f"""
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; border-bottom: 2px solid #CBD5E1; padding-bottom: 8px;">
                <span style="font-size: 20px; font-weight: 800; color: #F8FAFC;">📋 Block Investigation: <code style="font-size: 18px; color: #93C5FD; font-weight: 700; background: #1E293B; padding: 2px 8px; border-radius: 4px;">{safe_block_id}</code></span>
                <span class="badge-medium">{consensus_badge} · {breakdown_txt}</span>
            </div>
            """,
                unsafe_allow_html=True,
            )

            st.markdown("**Block Event / Log Context:**")
            mid_idx = len(active_anomaly.context_window) // 2
            timeline_html = []
            for idx, line in enumerate(active_anomaly.context_window):
                safe_line = sanitize_html_text(line)
                if idx == mid_idx:
                    timeline_html.append(f"<div class='log-row log-anomaly'>🔴 <b>[KEY EVENT]</b> {safe_line}</div>")
                else:
                    timeline_html.append(f"<div class='log-row log-normal'>⚪ [CONTEXT] {safe_line}</div>")
            st.markdown("".join(timeline_html), unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if "diagnosis_cache" not in st.session_state:
                st.session_state.diagnosis_cache = {}

            if active_anomaly.log_id not in st.session_state.diagnosis_cache:
                with st.spinner("AI Engine generating operational diagnosis..."):
                    report = diagnose_anomaly(active_anomaly)
                    st.session_state.diagnosis_cache[active_anomaly.log_id] = report
            else:
                report = st.session_state.diagnosis_cache[active_anomaly.log_id]

            badge_class = f"badge-{report.severity}"
            source_label = "LIVE GROQ LLM" if report.source == "llm" else "OFFLINE HEURISTIC FALLBACK"
            safe_explanation = sanitize_html_text(report.explanation)
            safe_severity = sanitize_html_text(report.severity.upper())
            safe_source = sanitize_html_text(source_label)

            st.markdown(
                f"""
            <div style="background: #182030; border: 1px solid #2A364F; border-radius: 8px; padding: 18px; margin-bottom: 16px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                    <span style="font-weight: 700; font-size: 15px; color: #F8FAFC;">🤖 Root-Cause Diagnosis</span>
                    <span>
                        <span class="badge-low">{safe_source}</span>
                        <span class="{badge_class}">{safe_severity} SEVERITY</span>
                    </span>
                </div>
                <div style="font-size: 13.5px; line-height: 1.6; color: #CBD5E1;">
                    {safe_explanation}
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            if report.error_detail:
                st.warning(f"LLM API unavailable (using fallback): {report.error_detail}")

            st.markdown("**Recommended Operational Remediation Playbook:**")
            for act in report.recommended_actions:
                st.code(act, language="bash")

            st.markdown("---")
            st.markdown("**Administrator Triage & Sensitivity Feedback:**")
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("✅ Confirm Incident (Valid Anomaly)", key=f"btn_conf_{active_anomaly.log_id}", use_container_width=True):
                    save_feedback(active_anomaly.log_id, "confirmed")
                    persist_adapted_thresholds()
                    get_cached_block_detections.clear()
                    st.success("Incident confirmed. Feedback recorded.")
                    time.sleep(0.3)
                    st.rerun()

            with col_btn2:
                if st.button("❌ Suppress Alert (Mark False Alarm)", key=f"btn_dism_{active_anomaly.log_id}", use_container_width=True):
                    save_feedback(active_anomaly.log_id, "dismissed")
                    new_cutoff = persist_adapted_thresholds()
                    get_cached_block_detections.clear()
                    cutoff_txt = f" (Threshold adapted to {new_cutoff:.4f})" if new_cutoff is not None else ""
                    st.warning(f"Alert suppressed. Detection sensitivity updated{cutoff_txt}.")
                    time.sleep(0.3)
                    st.rerun()
