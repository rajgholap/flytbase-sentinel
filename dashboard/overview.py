from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import SEVERITY_COLORS, apply_plotly_dark, kpi_card
from database.repository import SentinelRepository


def render_overview(
    repo: SentinelRepository,
    selected_session_id: str | None,
    db_health: dict,
    provider_status_label: str,
    provider_name: str,
    on_seed_callback=None,
) -> None:
    metrics = repo.get_overview_metrics(session_id=selected_session_id)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_card("Total Frames", metrics["total_frames"], "Indexed frames", "#38BDF8")
    with c2:
        kpi_card("Objects Detected", metrics["total_detections"], "Raw detections", "#E2E8F0")
    with c3:
        kpi_card("Events Identified", metrics["total_events"], "Lifecycle events", "#A78BFA")
    with c4:
        kpi_card("Active Alerts", metrics["active_alerts"], "Open alerts", "#F59E0B")
    with c5:
        kpi_card("Critical Alerts", metrics["critical_alerts"], "High priority", "#EF4444")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # FlytBase-inspired autonomous dock readiness & failsafe status strip (clearly marked simulated)
    st.markdown(
        """
        <div class="info-panel" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;padding:0.65rem 1rem;">
            <div style="font-size:0.82rem;color:#CBD5E1;">
                <span class="pill pill-amber">SIMULATED DOCK</span>
                <b>DOCK-01 (Sentinel Compound)</b> &nbsp;·&nbsp;
                Link: <code style="color:#86EFAC;">LTE Nominal</code> &nbsp;·&nbsp;
                RTH / FTS Failsafe: <code style="color:#86EFAC;">ARMED</code> &nbsp;·&nbsp;
                Geofences: <code style="color:#7DD3FC;">6 Active Zones</code>
            </div>
            <div style="font-size:0.78rem;color:#94A3B8;">
                Air-Gapped Ready · Deterministic Alert Authority
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    events = repo.list_events(session_id=selected_session_id, limit=500)
    alerts = repo.list_alerts(session_id=selected_session_id, limit=500)
    detections = repo.get_detections(session_id=selected_session_id)

    if not events and metrics["total_frames"] == 0:
        st.markdown(
            """
            <div class="info-panel" style="padding:1.25rem 1.4rem;border-color:#0284C7;">
                <h4 style="margin:0 0 0.4rem 0;color:#F8FAFC;">Welcome to FlytBase Sentinel</h4>
                <p style="margin:0;color:#CBD5E1;font-size:0.92rem;">
                    No monitoring sessions exist in the database yet. Load the 12 deterministic synthetic scenarios
                    (<b>134 frames</b> across 6 geofenced property zones) through the full 13-node LangGraph workflow
                    to explore events, alerts, recommendations, frame search, and grounded Q&amp;A immediately — or
                    run any scenario frame-by-frame in <b>Live Monitoring</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if on_seed_callback is not None:
            if st.button("⚡ Load Demo Data — Seed All 12 Scenarios (134 Frames)", type="primary"):
                seeded_count, seed_errors = on_seed_callback()
                if seed_errors:
                    st.session_state["_seed_feedback"] = (
                        "warning",
                        f"Seeded {seeded_count}/12 scenarios. Errors: {'; '.join(seed_errors[:3])}",
                    )
                else:
                    st.session_state["_seed_feedback"] = (
                        "success",
                        f"Seeded all {seeded_count}/12 synthetic scenarios (134 frames) through LangGraph.",
                    )
                st.rerun()
        return

    col_l, col_r = st.columns([3, 2])
    with col_l:
        if events:
            df_ev = pd.DataFrame(events)
            df_ev["first_seen"] = pd.to_datetime(df_ev["first_seen"])
            df_ev["hour_bucket"] = df_ev["first_seen"].dt.floor("h")
            trend = (
                df_ev.groupby(["hour_bucket", "severity"])
                .size()
                .reset_index(name="Events")
            )
            fig = px.bar(
                trend,
                x="hour_bucket",
                y="Events",
                color="severity",
                color_discrete_map=SEVERITY_COLORS,
                title="Event Trend by Severity (Hourly)",
                labels={"hour_bucket": "Hour", "Events": "Events"},
            )
            fig.update_layout(bargap=0.28)
            fig.update_xaxes(dtick=3600000, tickformat="%H:%M")
            apply_plotly_dark(fig, height=340)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No events available for trend plotting.")

    with col_r:
        if alerts:
            df_al = pd.DataFrame(alerts)
            sev_counts = df_al["severity"].value_counts().reset_index()
            sev_counts.columns = ["severity", "count"]
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=sev_counts["severity"],
                        values=sev_counts["count"],
                        hole=0.58,
                        textfont=dict(color="#FFFFFF", size=12),
                        marker=dict(
                            colors=[SEVERITY_COLORS.get(s, "#64748B") for s in sev_counts["severity"]]
                        ),
                    )
                ]
            )
            fig_pie.update_layout(title="Alert Severity Distribution")
            apply_plotly_dark(fig_pie, height=340)
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No alerts generated in this scope.")

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        if events:
            df_zone = pd.DataFrame(events)["location"].fillna("Unknown").value_counts().reset_index()
            df_zone.columns = ["Location", "Events"]
            fig_z = px.bar(
                df_zone,
                x="Events",
                y="Location",
                orientation="h",
                title="Events by Property Zone",
                color_discrete_sequence=["#00D4FF"],
            )
            apply_plotly_dark(fig_z, height=300)
            st.plotly_chart(fig_z, use_container_width=True)
    with col_b2:
        if detections:
            df_obj = pd.DataFrame(detections)["object_type"].value_counts().reset_index()
            df_obj.columns = ["Object Type", "Count"]
            fig_o = px.bar(
                df_obj,
                x="Object Type",
                y="Count",
                title="Detected Object Class Distribution",
                color_discrete_sequence=["#22C55E"],
            )
            apply_plotly_dark(fig_o, height=300)
            st.plotly_chart(fig_o, use_container_width=True)

    st.caption(
        f"Database: **{db_health.get('provider', 'sqlite').upper()}** "
        f"({'Healthy' if db_health.get('healthy') else 'Error'})  ·  "
        f"Active AI Provider: **{provider_name}** ({provider_status_label})  ·  "
        "Security decisions are 100% deterministic rule-engine outputs."
    )

    # Alarm-triggered autonomous dispatch simulation (inspired by FlytBase PIDS / Flinks integration)
    with st.expander("Simulate Alarm-Triggered Dock Response (PIDS Perimeter Breach)"):
        st.caption(
            "Demonstrates FlytBase-style sensor-to-dock dispatch: runs the `SCN06` after-hours Restricted Zone "
            "intrusion scenario through the full 13-node LangGraph workflow as an alarm-triggered mission."
        )
        if st.button("Dispatch Drone on Simulated Perimeter Alarm", key="pids_dispatch_btn"):
            import uuid
            from datetime import datetime as _dt

            from agents.graph import build_sentinel_graph
            from agents.nodes import SentinelRuntimeDeps
            from config.settings import load_security_rules
            from events.rule_engine import SecurityRuleEngine
            from providers.factory import create_provider
            from simulation.scenarios import get_scenario_by_id

            scn = get_scenario_by_id("SCN06")
            if scn:
                sid = f"ALARM-{_dt.utcnow().strftime('%H%M%S')}-{uuid.uuid4().hex[:4]}"
                repo.upsert_session(
                    sid,
                    "PIDS Alarm Dispatch: Restricted Zone",
                    "synthetic",
                    "RUNNING",
                    started_at=scn.start_time,
                    metadata_json={"trigger": "perimeter_sensor", "scenario_id": "SCN06"},
                )
                deps = SentinelRuntimeDeps(
                    repository=repo,
                    provider=create_provider("builtin"),
                    rule_engine=SecurityRuleEngine(load_security_rules()),
                    external_ai_enabled=False,
                )
                graph = build_sentinel_graph(deps)
                st_data = {
                    "session_id": sid,
                    "session_name": "PIDS Alarm Dispatch: Restricted Zone",
                    "input_mode": "synthetic",
                    "tracked_entities_snapshot": {},
                    "event_manager_snapshot": {},
                    "alert_manager_snapshot": {},
                    "detection_history": [],
                    "errors": [],
                }
                for idx, fr in enumerate(scn.frames):
                    st_data = graph.invoke(
                        {
                            **st_data,
                            "frame_index": idx,
                            "raw_input": fr.model_dump(),
                            "session_complete": idx == len(scn.frames) - 1,
                        }
                    )
                st.success(
                    f"Simulated dock dispatch completed under `{sid}`. "
                    "Open **Security Alerts** or select it in **Session Scope** to inspect evidence & recommendation."
                )
                st.rerun()
