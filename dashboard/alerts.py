from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard.theme import SEVERITY_COLORS, severity_pill
from database.repository import SentinelRepository
from events.rule_engine import get_rule_recommendation
from storage.base import BaseMediaStorage


def render_alerts(
    repo: SentinelRepository,
    selected_session_id: str | None,
    storage: BaseMediaStorage | None = None,
) -> None:
    c1, c2 = st.columns(2)
    with c1:
        sev = st.selectbox("Filter Severity", ["ALL", "CRITICAL", "HIGH", "MEDIUM", "LOW"])
    with c2:
        status = st.selectbox("Filter Status", ["ALL", "OPEN", "ACKNOWLEDGED"])

    alerts = repo.list_alerts(
        session_id=selected_session_id,
        severity=None if sev == "ALL" else sev,
        status=None if status == "ALL" else status,
        limit=300,
    )

    if not alerts:
        st.info("No alerts match the current filter.")
        return

    export_rows = [
        {
            "alert_id": a["alert_id"],
            "event_id": a["event_id"],
            "severity": a["severity"],
            "rule_name": a["rule_name"],
            "reason": a["alert_message"],
            "recommendation": get_rule_recommendation(a["rule_name"], a.get("location") or "property"),
            "location": a["location"],
            "tracking_id": a["tracking_id"],
            "timestamp": a["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
            "confidence": a.get("confidence"),
            "status": a["status"],
            "evidence_frame_ids": ", ".join(a.get("supporting_frame_ids") or []),
        }
        for a in alerts
    ]

    hdr_col, dl_csv_col, dl_json_col = st.columns([2.8, 1.3, 1.3])
    with hdr_col:
        st.caption(f"Showing **{len(alerts)}** deterministic rule-derived alert(s) with actionable recommendations.")
    with dl_csv_col:
        st.download_button(
            "Export CSV",
            data=pd.DataFrame(export_rows).to_csv(index=False),
            file_name="sentinel_alerts_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl_json_col:
        st.download_button(
            "Export JSON",
            data=json.dumps(export_rows, indent=2),
            file_name="sentinel_alerts_report.json",
            mime="application/json",
            use_container_width=True,
        )

    for alt in alerts:
        border_color = SEVERITY_COLORS.get(alt["severity"], "#64748B")
        frames_txt = ", ".join((alt.get("supporting_frame_ids") or [])[:12]) or "None"
        conf = alt.get("confidence")
        conf_str = f"{conf:.2f}" if isinstance(conf, (int, float)) else "N/A"
        ack_str = (
            f"Acknowledged at {alt['acknowledged_at'].strftime('%Y-%m-%d %H:%M:%S')}"
            if alt.get("acknowledged_at")
            else "Pending operator acknowledgement"
        )

        rec = get_rule_recommendation(alt["rule_name"], alt.get("location") or "property")

        col_card, col_btn = st.columns([3.7, 1.7])
        with col_card:
            st.markdown(
                f"""
                <div class="alert-card" style="border-left-color:{border_color};">
                    {severity_pill(alt['severity'])}
                    <span class="pill pill-cyan">RULE-DERIVED</span>
                    <strong style="color:#F1F5F9;">{alt['rule_name']}</strong>
                    &nbsp;<code>{alt['alert_id']}</code>
                    <div style="color:#CBD5E1;margin-top:0.35rem;">{alt['alert_message']}</div>
                    <div style="color:#7DD3FC;font-size:0.82rem;margin-top:0.3rem;">
                        <b>Recommendation:</b> {rec}
                    </div>
                    <div style="color:#94A3B8;font-size:0.78rem;margin-top:0.35rem;">
                        Zone: <b>{alt['location']}</b> · Entity: <code>{alt['tracking_id']}</code> ·
                        Time: <code>{alt['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}</code> ·
                        Confidence: <code>{conf_str}</code><br/>
                        Evidence frames: <code>{frames_txt}</code> · Status: <b>{alt['status']}</b> ({ack_str})
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_btn:
            st.markdown("<div style='height:1.1rem;'></div>", unsafe_allow_html=True)
            if alt["status"] == "OPEN":
                if st.button("Acknowledge", key=f"ack_{alt['alert_id']}", use_container_width=True):
                    repo.acknowledge_alert(alt["alert_id"])
                    st.rerun()
            else:
                st.caption("✓ Acked")

        # Visual evidence frame thumbnails directly inside alert card
        ev_ids = list(alt.get("supporting_frame_ids") or [])
        if storage is not None and ev_ids:
            sample_ids = ev_ids[:3]
            img_map = repo.get_frame_image_paths(sample_ids)
            loaded = [
                (fid, b)
                for fid in sample_ids
                if fid in img_map and (b := storage.load_bytes(img_map[fid]))
            ]
            if loaded:
                with st.expander(f"View Evidence Frame(s) ({len(ev_ids)} linked — showing {len(loaded)})"):
                    cols = st.columns(len(loaded))
                    for col, (fid, raw_b) in zip(cols, loaded):
                        with col:
                            st.image(raw_b, caption=fid, use_column_width=True)
