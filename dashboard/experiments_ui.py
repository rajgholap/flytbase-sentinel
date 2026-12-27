from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import apply_plotly_dark
from evaluation.experiments import run_all_experiments


def render_experiments() -> None:
    if st.button("▶ Run All Synthetic Experiments (Exps 1–3)", type="primary"):
        with st.spinner("Evaluating deterministic scenarios against synthetic ground truth..."):
            st.session_state["experiment_results"] = run_all_experiments()

    res = st.session_state.get("experiment_results")
    if res is None:
        res = run_all_experiments()
        st.session_state["experiment_results"] = res

    st.warning(res["disclaimer"])

    # Experiment 1
    exp1 = res["experiment_1"]
    st.markdown(f"### {exp1['name']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Event Reduction", f"{exp1['event_reduction_pct']}%", "Contextual vs. naive")
    c2.metric("Alert Reduction", f"{exp1['alert_reduction_pct']}%", "Deduplicated & cooldown")
    c3.metric(
        "Temporal Rules",
        "Supported",
        "Loitering & re-entry",
    )

    df_e1 = pd.DataFrame(
        [
            {"Method": "Independent Frame", "Metric": "Events", "Count": exp1["independent_frame"]["events_emitted"]},
            {"Method": "Contextual Tracking", "Metric": "Events", "Count": exp1["contextual_tracking"]["events_emitted"]},
            {"Method": "Independent Frame", "Metric": "Alerts", "Count": exp1["independent_frame"]["alerts_emitted"]},
            {"Method": "Contextual Tracking", "Metric": "Alerts", "Count": exp1["contextual_tracking"]["alerts_emitted"]},
        ]
    )
    fig1 = px.bar(
        df_e1, x="Metric", y="Count", color="Method", barmode="group",
        color_discrete_map={"Independent Frame": "#EF4444", "Contextual Tracking": "#00D4FF"},
        title="Noise Reduction: Frame-by-Frame vs. Stateful Tracking",
    )
    apply_plotly_dark(fig1, height=300)
    st.plotly_chart(fig1, use_container_width=True)

    # Experiment 2
    exp2 = res["experiment_2"]
    st.markdown(f"### {exp2['name']}")
    st.caption(
        f"Across 12 scenarios: **{exp2['total_raw_detections']}** raw detections consolidated into "
        f"**{exp2['total_consolidated_events']}** lifecycle events "
        f"(**{exp2['consolidation_reduction_pct']}%** reduction)."
    )
    df_e2 = pd.DataFrame(exp2["by_scenario"])
    fig2 = go.Figure(
        data=[
            go.Bar(name="Raw Detections", x=df_e2["scenario_id"], y=df_e2["raw_detections"], marker_color="#F59E0B"),
            go.Bar(name="Consolidated Events", x=df_e2["scenario_id"], y=df_e2["consolidated_events"], marker_color="#22C55E"),
        ]
    )
    fig2.update_layout(barmode="group", title="Per-Scenario Raw Detections vs Consolidated Events")
    apply_plotly_dark(fig2, height=300)
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(df_e2, use_container_width=True, hide_index=True)

    # Experiment 3
    exp3 = res["experiment_3"]
    st.markdown(f"### {exp3['name']}")
    df_e3 = pd.DataFrame(exp3["results"])
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_e3["loitering_threshold_s"], y=df_e3["precision"], mode="lines+markers", name="Precision", line=dict(color="#22C55E")))
    fig3.add_trace(go.Scatter(x=df_e3["loitering_threshold_s"], y=df_e3["recall"], mode="lines+markers", name="Recall", line=dict(color="#38BDF8")))
    fig3.add_trace(go.Scatter(x=df_e3["loitering_threshold_s"], y=df_e3["false_alert_rate"], mode="lines+markers", name="False Alert Rate", line=dict(color="#EF4444")))
    fig3.update_layout(
        title="Precision / Recall / False Alert Rate vs Loitering Threshold (s)",
        xaxis_title="Loitering Threshold (seconds)",
        yaxis_title="Score (0–1)",
    )
    apply_plotly_dark(fig3, height=300)
    st.plotly_chart(fig3, use_container_width=True)
    df_e3_disp = df_e3.rename(
        columns={
            "loitering_threshold_s": "Threshold (s)",
            "true_positives": "TP",
            "false_positives": "FP",
            "false_negatives": "FN",
            "total_alerts": "Alerts",
            "precision": "Precision",
            "recall": "Recall",
            "false_alert_rate": "False Rate",
            "duplicate_alert_rate": "Dup Rate",
            "avg_ms_per_frame": "ms/frame",
        }
    )
    st.dataframe(df_e3_disp, use_container_width=True, hide_index=True)

    st.info(
        f"**Optional Provider Comparison:** {res['experiment_4_providers']['status']} — "
        f"{res['experiment_4_providers']['note']}"
    )

    st.divider()
    st.markdown("### Fleet Scale Cost & Latency Profile (100 Docked Drones — Architectural Estimate)")
    st.caption(
        "Illustrative back-of-the-envelope estimate showing why cascaded gating (edge YOLO → deterministic rules → "
        "optional VLM on escalated events only) is essential at fleet scale."
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Naive VLM @ 1 fps (100 drones)", "8.64M calls/day", "100 × 86,400 sec/day", delta_color="off")
    m2.metric("Gated Escalation (~0.1% frames)", "~8,640 calls/day", "Edge YOLO + rules filter 99.9%", delta_color="normal")
    m3.metric("Built-in Deterministic Mode", "0 API calls/day", "Sub-ms rule evaluation/frame", delta_color="normal")

