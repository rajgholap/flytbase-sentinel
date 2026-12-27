from __future__ import annotations

from datetime import datetime, time

import pandas as pd
import streamlit as st

from config.settings import load_security_rules
from dashboard.theme import provenance_pill
from database.repository import SentinelRepository
from storage.base import BaseMediaStorage


def render_explorer(
    repo: SentinelRepository,
    storage: BaseMediaStorage,
    selected_session_id: str | None,
) -> None:
    rules_cfg = load_security_rules()
    zones = ["ALL"] + [z.name for z in rules_cfg.zones]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        zone = st.selectbox("Location", zones)
    with c2:
        obj_type = st.selectbox(
            "Object Type",
            ["ALL", "person", "car", "truck", "bus", "motorcycle", "bicycle"],
        )
    with c3:
        tracking_id = st.text_input("Tracking ID (exact)", placeholder="e.g. PER-LOIT-01").strip()
    with c4:
        src = st.selectbox("Input Source", ["ALL", "synthetic", "media"])

    t1, t2 = st.columns(2)
    with t1:
        use_time = st.checkbox("Filter by time range", value=False)
    start_dt = end_dt = None
    if use_time:
        with t2:
            d_val = st.date_input("Date", value=datetime(2026, 12, 26).date())
        st_col, et_col = st.columns(2)
        with st_col:
            t_start = st.time_input("Start Time", value=time(0, 0))
        with et_col:
            t_end = st.time_input("End Time", value=time(23, 59))
        start_dt = datetime.combine(d_val, t_start)
        end_dt = datetime.combine(d_val, t_end)

    frames = repo.search_frames(
        session_id=selected_session_id,
        location=None if zone == "ALL" else zone,
        object_type=None if obj_type == "ALL" else obj_type,
        tracking_id=tracking_id or None,
        input_source=None if src == "ALL" else src,
        start_time=start_dt,
        end_time=end_dt,
        limit=200,
    )

    if not frames:
        st.info("No indexed frames matched your search criteria.")
        return

    # Cross-reference frames that triggered deterministic alerts
    alert_frames: dict[str, str] = {}
    for a in repo.list_alerts(session_id=selected_session_id, limit=500):
        for fid in a.get("supporting_frame_ids") or []:
            prev = alert_frames.get(fid)
            if prev != "CRITICAL":
                alert_frames[fid] = a["severity"]

    st.caption(f"Retrieved **{len(frames)}** indexed frame(s) from database.")

    summary_rows = [
        {
            "Frame ID": f["frame_id"],
            "Timestamp": f["timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
            "Zone": f["location"],
            "Objects": len(f["detections"]),
            "Alert": alert_frames.get(f["frame_id"], "—"),
            "Source": f["input_source"],
            "Provider": f["description_provider"],
        }
        for f in frames
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Frame Preview & Detections")
    for f in frames[:12]:
        sev_tag = alert_frames.get(f["frame_id"])
        title_suffix = f"  |  🚨 {sev_tag}" if sev_tag else ""
        with st.expander(
            f"{f['frame_id']}  |  {f['timestamp'].strftime('%H:%M:%S')}  |  {f['location']}  |  {len(f['detections'])} obj{title_suffix}"
        ):
            col_i, col_d = st.columns([2, 3])
            with col_i:
                img_bytes = storage.load_bytes(f["image_path"]) if f.get("image_path") else None
                if img_bytes:
                    st.image(img_bytes, use_column_width=True)
                else:
                    st.caption("No temporary preview binary retained (metadata persisted in DB).")
            with col_d:
                alert_pill = (
                    f" <span class='pill pill-red'>ALERT: {sev_tag}</span>"
                    if sev_tag
                    else ""
                )
                st.markdown(provenance_pill(f["input_source"]) + alert_pill, unsafe_allow_html=True)
                st.write(f.get("description") or "")
                gps_txt = (
                    f"`{f['latitude']:.5f}`, `{f['longitude']:.5f}`"
                    if f.get("latitude") is not None and f.get("longitude") is not None
                    else "`N/A (uploaded media)`"
                )
                alt_txt = f"`{f['altitude']:.1f}m`" if f.get("altitude") is not None else "`N/A`"
                st.caption(
                    f"GPS: {gps_txt} · Alt: {alt_txt} · "
                    f"Description Provider: `{f['description_provider']}`"
                )
                if f["detections"]:
                    st.dataframe(
                        pd.DataFrame(f["detections"])[
                            ["tracking_id", "object_type", "confidence"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
