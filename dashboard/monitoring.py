from __future__ import annotations

import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agents.graph import build_sentinel_graph
from agents.nodes import SentinelRuntimeDeps
from config.settings import AppSettings, load_security_rules
from dashboard.theme import provenance_pill, severity_pill
from database.repository import SentinelRepository
from events.rule_engine import SecurityRuleEngine
from providers.base import BaseAIProvider
from simulation.frame_renderer import render_synthetic_frame_bytes
from simulation.scenarios import SyntheticFrame, build_all_scenarios
from simulation.video_builder import (
    build_saved_frames_preview_media,
    build_scenario_preview_media,
)
from storage.base import BaseMediaStorage
from vision.detector import YOLO11Detector
from vision.video_processor import (
    MediaValidationError,
    draw_detections_overlay,
    encode_frame_jpeg,
    iter_video_frames,
    load_image_from_bytes,
    save_temp_video,
    validate_upload_metadata,
)


def _init_live_state() -> None:
    defaults: dict[str, Any] = {
        "live_status": "IDLE",  # IDLE | RUNNING | PAUSED | COMPLETED
        "live_session_id": None,
        "live_scenario_id": "SCN04",
        "live_frame_idx": 0,
        "live_frames": [],
        "live_agent_state": {},
        "live_last_image": None,
        "live_last_alert_label": None,
        "live_last_frame_meta": None,
        "live_errors": [],
        "live_speed_s": 0.45,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_live_state() -> None:
    st.session_state["live_status"] = "IDLE"
    st.session_state["live_session_id"] = None
    st.session_state["live_frame_idx"] = 0
    st.session_state["live_frames"] = []
    st.session_state["live_agent_state"] = {}
    st.session_state["live_last_image"] = None
    st.session_state["live_last_alert_label"] = None
    st.session_state["live_last_frame_meta"] = None
    st.session_state["live_errors"] = []


def render_monitoring(
    repo: SentinelRepository,
    storage: BaseMediaStorage,
    provider: BaseAIProvider,
    external_ai_enabled: bool,
    settings: AppSettings,
    detector: YOLO11Detector,
    loitering_override: float | None = None,
    selected_session_id: str | None = None,
) -> None:
    _init_live_state()

    # When a specific session is selected in the sidebar, show THAT session's replay FIRST
    # so real MEDIA-* sessions never appear buried under Mode A synthetic controls.
    if selected_session_id:
        _render_session_replay(repo, storage, selected_session_id)
        st.divider()
        show_new_run = st.checkbox(
            "Start a New Monitoring Run (MODE A / MODE B)",
            value=False,
            key="toggle_new_run_when_scoped",
        )
        if show_new_run:
            mode = st.radio(
                "Operating Mode",
                ["MODE A: Synthetic Simulation", "MODE B: Actual Uploaded Media"],
                horizontal=True,
                key="live_mode_when_scoped",
            )
            if mode.startswith("MODE A"):
                _render_mode_a(repo, storage, provider, external_ai_enabled, loitering_override)
            else:
                _render_mode_b(repo, storage, provider, external_ai_enabled, settings, detector, loitering_override)
        return

    mode = st.radio(
        "Operating Mode",
        ["MODE A: Synthetic Simulation", "MODE B: Actual Uploaded Media"],
        horizontal=True,
        key="live_mode_default",
    )

    if mode.startswith("MODE A"):
        _render_mode_a(repo, storage, provider, external_ai_enabled, loitering_override)
    else:
        _render_mode_b(repo, storage, provider, external_ai_enabled, settings, detector, loitering_override)


def _render_frame_panel(
    container: Any,
    img_bytes: bytes,
    meta: dict[str, Any],
    errors: list[str],
) -> None:
    container.empty()
    with container.container():
        col_img, col_info = st.columns([3, 2])
        with col_img:
            st.image(
                img_bytes,
                caption=f"{meta['frame_id']} — {meta['timestamp']}",
                use_column_width=True,
            )
            st.markdown(
                provenance_pill(meta["input_source"])
                + f" <span class='pill pill-slate'>DESC: {meta['desc_provider']}</span>",
                unsafe_allow_html=True,
            )
            st.write(meta["description"])
        with col_info:
            tel_badge = "VALID" if meta["telemetry_valid"] else "INVALID"
            st.markdown(
                f"""
                <div class="info-panel">
                    <strong>Telemetry</strong> &nbsp;<code>{tel_badge}</code><br/>
                    Zone: <b>{meta['location']}</b><br/>
                    Lat / Lon: <code style="white-space:nowrap;">{meta['lat']}, {meta['lon']}</code><br/>
                    Altitude: <code>{meta['alt']} m</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if meta["detections"]:
                st.markdown("**Frame Detections**")
                det_df = pd.DataFrame(meta["detections"])[
                    ["tracking_id", "object_type", "confidence"]
                ].rename(
                    columns={
                        "tracking_id": "Entity ID",
                        "object_type": "Object",
                        "confidence": "Confidence",
                    }
                )
                st.dataframe(
                    det_df,
                    use_container_width=True,
                    hide_index=True,
                    key=f"det_tbl_{meta['frame_id']}",
                )
            else:
                st.caption("No target objects detected in this frame.")

            if meta["active_events"]:
                st.markdown("**Active Consolidated Events**")
                for e in meta["active_events"]:
                    st.markdown(
                        f"{severity_pill(e.get('severity', 'NONE'))} "
                        f"**{e['event_type']}** · `{e['tracking_id']}` · {e['duration']:.0f}s · `{e['status']}`",
                        unsafe_allow_html=True,
                    )

            if meta["alerts_step"]:
                for a in meta["alerts_step"]:
                    rec = a.get("recommendation") or ""
                    rec_suffix = f" **Recommendation:** {rec}" if rec else ""
                    st.error(f"🚨 {a['severity']} | {a['rule_name']}: {a['alert_message']}{rec_suffix}")

        if errors:
            with st.expander(f"Pipeline Warnings / Errors ({len(errors)})"):
                for err in errors[-10:]:
                    st.warning(err)


def _render_playable_video_block(
    media: dict[str, bytes | None],
    label: str,
    dl_name: str,
    is_real_media: bool = False,
) -> None:
    badge_html = (
        "<span class='pill pill-green'>REAL MODEL INFERENCE</span>"
        if is_real_media
        else "<span class='pill pill-amber'>SYNTHETIC PREVIEW</span>"
    )
    st.markdown(f"{badge_html} <b>{label}</b>", unsafe_allow_html=True)
    if media.get("webm"):
        st.video(media["webm"], format="video/webm")
    elif media.get("gif"):
        st.image(media["gif"], use_column_width=True)
    else:
        st.info("Could not compile video preview for this session.")

    mp4_label = "Download Annotated MP4" if is_real_media else "Download Synthetic MP4 (for Mode B test)"
    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        if media.get("mp4"):
            st.download_button(
                mp4_label,
                data=media["mp4"],
                file_name=f"{dl_name}.mp4",
                mime="video/mp4",
                use_container_width=True,
                key=f"dl_mp4_{dl_name}",
            )
    with c_dl2:
        if media.get("gif"):
            st.download_button(
                "Download Animated GIF",
                data=media["gif"],
                file_name=f"{dl_name}.gif",
                mime="image/gif",
                use_container_width=True,
                key=f"dl_gif_{dl_name}",
            )


def _render_session_replay(
    repo: SentinelRepository,
    storage: BaseMediaStorage,
    session_id: str,
) -> None:
    sess = repo.get_session(session_id)
    is_real_media = bool(sess and sess.get("input_mode") == "media")
    mode_tag = "Real Media (YOLO11n)" if is_real_media else "Synthetic Simulation"
    st.markdown(f"### Recorded Session Replay — `{session_id}`")
    st.caption(
        f"**Session:** {sess['session_name'] if sess else session_id} · **Mode:** `{mode_tag}` · "
        "Switch sidebar **Session Scope** to `ALL` to start a fresh run directly."
    )
    frames = repo.search_frames(session_id=session_id, limit=500)
    if not frames:
        st.info("No saved frames found for this session.")
        return

    # Reverse from desc to chronological order for smooth playback scrubbing
    frames = list(reversed(frames))

    tab_video, tab_scrub = st.tabs(["Playable Video", "Frame-by-Frame Scrubber"])

    with tab_video:
        raw_imgs = [
            b
            for f_item in frames
            if f_item.get("image_path") and (b := storage.load_bytes(f_item["image_path"]))
        ]
        if raw_imgs:
            cache_key = f"_replay_media_v2_aerial_{session_id}_{len(raw_imgs)}"
            if cache_key not in st.session_state:
                with st.spinner("Compiling playable video clip..."):
                    st.session_state[cache_key] = build_saved_frames_preview_media(raw_imgs, fps=2.0)
            _render_playable_video_block(
                st.session_state[cache_key],
                f"{session_id} ({len(raw_imgs)} frames @ 2.0 fps)",
                session_id.replace(":", "_"),
                is_real_media=is_real_media,
            )
        else:
            st.info("No saved preview frames found in temporary storage for this session.")

    with tab_scrub:
        frame_pos = st.slider(
            "Scrub Frame",
            min_value=1,
            max_value=len(frames),
            value=1,
            key=f"replay_slider_{session_id}",
        )
        f = frames[frame_pos - 1]
        img_bytes = storage.load_bytes(f["image_path"]) if f.get("image_path") else None

        col_i, col_m = st.columns([3, 2])
        with col_i:
            if img_bytes:
                st.image(
                    img_bytes,
                    caption=f"{f['frame_id']} — {f['timestamp'].strftime('%Y-%m-%d %H:%M:%S')} (Frame {frame_pos}/{len(frames)})",
                    use_column_width=True,
                )
            else:
                st.info("Preview image not retained in temporary storage (metadata persisted in DB).")
            st.markdown(
                provenance_pill(f["input_source"])
                + f" <span class='pill pill-slate'>DESC: {f.get('description_provider', 'builtin')}</span>",
                unsafe_allow_html=True,
            )
            st.write(f.get("description") or "")
        with col_m:
            st.markdown(
                f"""
                <div class="info-panel">
                    <strong>Recorded Telemetry</strong><br/>
                    Zone: <b>{f.get('location')}</b><br/>
                    Lat / Lon: <code style="white-space:nowrap;">{f.get('latitude')}, {f.get('longitude')}</code><br/>
                    Altitude: <code>{f.get('altitude')} m</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if f.get("detections"):
                det_df = pd.DataFrame(f["detections"])[
                    ["tracking_id", "object_type", "confidence"]
                ].rename(
                    columns={
                        "tracking_id": "Entity ID",
                        "object_type": "Object",
                        "confidence": "Confidence",
                    }
                )
                st.dataframe(det_df, use_container_width=True, hide_index=True)
            else:
                st.caption("No target objects recorded in this frame.")


def _render_mode_a(
    repo: SentinelRepository,
    storage: BaseMediaStorage,
    provider: BaseAIProvider,
    external_ai_enabled: bool,
    loitering_override: float | None,
) -> None:
    scenarios = build_all_scenarios()
    scn_map = {f"{s.scenario_id} — {s.name} ({s.frame_count} frames)": s for s in scenarios}

    c_sel, c_spd = st.columns([3, 1])
    with c_sel:
        selected_label = st.selectbox("Select Scenario", list(scn_map.keys()))
        scenario = scn_map[selected_label]
    with c_spd:
        speed_s = st.slider(
            "Frame Delay (s)", min_value=0.05, max_value=1.5, value=float(st.session_state["live_speed_s"]), step=0.05
        )
        st.session_state["live_speed_s"] = speed_s

    st.caption(f"{scenario.summary}  |  **Source:** `SYNTHETIC SIMULATION` (not real video inference)")

    with st.expander(f"🎬 Preview Synthetic Video — {scenario.scenario_id} ({scenario.frame_count} frames)", expanded=False):
        scn_cache_key = f"_scn_preview_v2_aerial_{scenario.scenario_id}"
        if scn_cache_key not in st.session_state:
            with st.spinner(f"Rendering playable synthetic clip for {scenario.scenario_id}..."):
                st.session_state[scn_cache_key] = build_scenario_preview_media(scenario.frames, fps=2.0)
        _render_playable_video_block(
            st.session_state[scn_cache_key],
            f"{scenario.scenario_id}: {scenario.name} (2.0 fps)",
            scenario.scenario_id,
        )

    b1, b2, b3, b4 = st.columns(4)
    start_clicked = b1.button("▶ Start", use_container_width=True, type="primary")
    pause_clicked = b2.button("⏸ Pause", use_container_width=True)
    resume_clicked = b3.button("⏯ Resume", use_container_width=True)
    reset_clicked = b4.button("↺ Reset", use_container_width=True)

    status_slot = st.empty()
    progress_slot = st.empty()
    frame_slot = st.empty()
    summary_slot = st.empty()

    if reset_clicked:
        _reset_live_state()

    if pause_clicked:
        if st.session_state["live_status"] in ("RUNNING", "IDLE") and st.session_state["live_frames"]:
            st.session_state["live_status"] = "PAUSED"

    should_stream = False
    if start_clicked:
        _reset_live_state()
        sid = f"{scenario.scenario_id}-{datetime.utcnow().strftime('%H%M%S')}-{uuid.uuid4().hex[:4]}"
        repo.upsert_session(
            session_id=sid,
            session_name=f"{scenario.scenario_id}: {scenario.name}",
            input_mode="synthetic",
            processing_status="RUNNING",
            started_at=scenario.start_time,
            metadata_json={"scenario_id": scenario.scenario_id},
        )
        st.session_state["live_status"] = "RUNNING"
        st.session_state["live_session_id"] = sid
        st.session_state["live_scenario_id"] = scenario.scenario_id
        st.session_state["live_frames"] = [f.model_dump(mode="json") for f in scenario.frames]
        st.session_state["live_frame_idx"] = 0
        st.session_state["live_agent_state"] = {
            "session_id": sid,
            "session_name": f"{scenario.scenario_id}: {scenario.name}",
            "input_mode": "synthetic",
            "tracked_entities_snapshot": {},
            "event_manager_snapshot": {},
            "alert_manager_snapshot": {},
            "detection_history": [],
            "errors": [],
        }
        should_stream = True
    elif resume_clicked and st.session_state["live_frames"] and st.session_state["live_frame_idx"] < len(st.session_state["live_frames"]):
        st.session_state["live_status"] = "RUNNING"
        should_stream = True

    frames_buf: list[dict[str, Any]] = st.session_state["live_frames"]
    total = len(frames_buf)

    # Smooth in-place sequential streaming (NO full-page st.rerun flicker or 404 drops!)
    if should_stream and total > 0:
        rule_engine = SecurityRuleEngine(
            load_security_rules(), loitering_threshold_override=loitering_override
        )
        deps = SentinelRuntimeDeps(
            repository=repo,
            storage=storage,
            provider=provider,
            rule_engine=rule_engine,
            external_ai_enabled=external_ai_enabled,
        )
        graph = build_sentinel_graph(deps)

        start_idx = int(st.session_state["live_frame_idx"])
        for idx in range(start_idx, total):
            raw_frame = frames_buf[idx]
            s_frame = SyntheticFrame.model_validate(raw_frame)
            img_bytes = render_synthetic_frame_bytes(s_frame)

            step_in = {
                **st.session_state["live_agent_state"],
                "frame_index": idx,
                "raw_input": s_frame.model_dump(),
                "image_bytes": img_bytes,
                "image_path": None,
                "session_complete": (idx == total - 1),
            }
            out_state = graph.invoke(step_in)

            new_alerts = out_state.get("new_alerts") or []
            alert_lbl = (
                f"{new_alerts[0]['severity']} - {new_alerts[0]['rule_name']}"
                if new_alerts
                else None
            )
            if alert_lbl:
                img_bytes = render_synthetic_frame_bytes(s_frame, alert_label=alert_lbl)
                st.session_state["live_last_alert_label"] = alert_lbl

            st.session_state["live_agent_state"] = {
                k: v
                for k, v in out_state.items()
                if k not in ("image_bytes", "raw_input")
            }
            meta = {
                "frame_id": s_frame.frame_id,
                "timestamp": s_frame.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "location": out_state.get("correlated_zone"),
                "lat": s_frame.latitude,
                "lon": s_frame.longitude,
                "alt": s_frame.altitude,
                "telemetry_valid": out_state.get("telemetry_valid", True),
                "description": out_state.get("visual_description"),
                "desc_provider": out_state.get("description_provider", "builtin"),
                "detections": out_state.get("raw_detections") or [],
                "active_events": list((out_state.get("event_manager_snapshot") or {}).get("active_events", {}).values()),
                "alerts_step": new_alerts,
                "input_source": "synthetic",
            }
            st.session_state["live_last_image"] = img_bytes
            st.session_state["live_last_frame_meta"] = meta
            st.session_state["live_errors"] = out_state.get("errors") or []
            st.session_state["live_frame_idx"] = idx + 1

            status_slot.markdown(
                f"**Status:** `RUNNING`  |  **Session:** `{st.session_state['live_session_id']}`  |  "
                f"**Progress:** {idx + 1} / {total} frames"
            )
            progress_slot.progress((idx + 1) / total)
            _render_frame_panel(frame_slot, img_bytes, meta, st.session_state["live_errors"])

            if idx + 1 < total:
                time.sleep(float(st.session_state["live_speed_s"]))

        st.session_state["live_status"] = "COMPLETED"

    # Render resting state cleanly (IDLE / PAUSED / COMPLETED)
    status = st.session_state["live_status"]
    idx_now = min(int(st.session_state["live_frame_idx"]), total)
    status_slot.markdown(
        f"**Status:** `{status}`  |  **Session:** `{st.session_state['live_session_id'] or 'None'}`  |  "
        f"**Progress:** {idx_now} / {total} frames"
    )
    if total > 0:
        progress_slot.progress(idx_now / max(1, total))

    if st.session_state["live_last_image"] and st.session_state["live_last_frame_meta"]:
        _render_frame_panel(
            frame_slot,
            st.session_state["live_last_image"],
            st.session_state["live_last_frame_meta"],
            st.session_state["live_errors"],
        )

    if status == "COMPLETED":
        summary = (st.session_state["live_agent_state"] or {}).get("session_summary")
        if summary:
            summary_slot.success(f"**Session Completed — Grounded Summary:** {summary}")


def _render_mode_b(
    repo: SentinelRepository,
    storage: BaseMediaStorage,
    provider: BaseAIProvider,
    external_ai_enabled: bool,
    settings: AppSettings,
    detector: YOLO11Detector,
    loitering_override: float | None,
) -> None:
    st.markdown(
        """
        <div class="info-panel">
            <strong>Mode B — Real Image / Video Pipeline</strong><br/>
            Processes uploaded <code>JPG</code>, <code>JPEG</code>, <code>PNG</code>, or <code>MP4</code> using streaming
            OpenCV frame extraction, lazy-loaded <b>YOLO11n (CPU)</b>, and <b>ByteTrack</b> session tracking.
            No fake detections are ever fabricated if the model weights cannot be downloaded.
        </div>
        """,
        unsafe_allow_html=True,
    )

    rules_cfg = load_security_rules()
    zone_names = [z.name for z in rules_cfg.zones]

    c1, c2, c3, c4 = st.columns([1.4, 1.1, 1.0, 1.1])
    with c1:
        assigned_zone = st.selectbox("Assign Property Zone", zone_names, index=0)
    with c2:
        sample_fps = st.slider(
            "Video Sample Rate (fps)",
            0.5,
            4.0,
            2.0,
            0.5,
            help="Use >= 2.0 fps for ByteTrack continuous IDs; below 2.0 fps falls back to per-frame predict() to prevent missed tracks.",
        )
    with c3:
        max_frames = st.number_input("Max Frames", min_value=1, max_value=120, value=60)
    with c4:
        conf_thresh = st.slider(
            "YOLO Confidence",
            0.15,
            0.75,
            0.25,
            0.05,
            help="Lower values (0.20–0.25) improve small/aerial object recall; higher reduces false positives.",
        )

    after_hours_test = st.checkbox(
        "Simulate after-hours clip timestamp (23:30) for testing Rule 2 on uploaded video",
        value=False,
    )

    uploaded = st.file_uploader(
        "Upload drone image or video",
        type=["jpg", "jpeg", "png", "mp4"],
        help=f"Max size: {settings.vision.max_upload_mb} MB. Videos are streamed via OpenCV.",
    )

    if uploaded is None:
        return

    try:
        raw_bytes = uploaded.getvalue()
        suffix = validate_upload_metadata(
            uploaded.name, len(raw_bytes), max_upload_mb=settings.vision.max_upload_mb
        )
    except MediaValidationError as exc:
        st.error(str(exc))
        return

    if st.button("🚀 Run Real Media Analysis", type="primary"):
        sid = f"MEDIA-{datetime.utcnow().strftime('%H%M%S')}-{uuid.uuid4().hex[:4]}"
        repo.upsert_session(
            session_id=sid,
            session_name=f"Media: {uploaded.name}",
            input_mode="media",
            processing_status="RUNNING",
            metadata_json={"filename": uploaded.name, "zone": assigned_zone},
        )

        det_status = detector.load()
        detector.confidence_threshold = float(conf_thresh)
        if not det_status.available:
            st.warning(det_status.message)

        clip_start_ts = (
            datetime.utcnow().replace(hour=23, minute=30, second=0, microsecond=0)
            if after_hours_test
            else datetime.utcnow()
        )

        rule_engine = SecurityRuleEngine(
            rules_cfg, loitering_threshold_override=loitering_override
        )
        deps = SentinelRuntimeDeps(
            repository=repo,
            storage=storage,
            provider=provider,
            rule_engine=rule_engine,
            external_ai_enabled=external_ai_enabled,
        )
        graph = build_sentinel_graph(deps)

        state: dict[str, Any] = {
            "session_id": sid,
            "session_name": f"Media: {uploaded.name}",
            "input_mode": "media",
            "tracked_entities_snapshot": {},
            "event_manager_snapshot": {},
            "alert_manager_snapshot": {},
            "detection_history": [],
            "errors": [],
        }

        temp_video_path: Path | None = None
        progress = st.progress(0.0)
        preview = st.empty()
        processed = 0
        try:
            if suffix in (".jpg", ".jpeg", ".png"):
                frames_iter = [load_image_from_bytes(raw_bytes, f"{sid}-F001", start_time=clip_start_ts)]
                use_tracking = False
            else:
                detector.reset_tracker()
                temp_video_path = save_temp_video(raw_bytes, suffix=".mp4")
                frames_iter = list(
                    iter_video_frames(
                        temp_video_path,
                        session_id=sid,
                        sample_fps=sample_fps,
                        max_duration_seconds=settings.vision.max_video_duration_seconds,
                        max_frames=int(max_frames),
                        start_time=clip_start_ts,
                    )
                )
                # Stress testing across 3 real videos proved 1.0 fps still drops ByteTrack to 0 on sparse clips;
                # use ByteTrack at >= 2.0 fps and per-frame predict() below 2.0 fps.
                use_tracking = sample_fps >= 2.0

            total = max(1, len(frames_iter))
            for idx, ef in enumerate(frames_iter):
                preds, infer_err = detector.detect_frame(
                    ef.image_bgr, ef.frame_id, ef.timestamp, use_tracking=use_tracking
                )
                det_dicts = [p.model_dump(mode="json") for p in preds]
                annotated = draw_detections_overlay(
                    ef.image_bgr,
                    det_dicts,
                    badge_text=(
                        "REAL MODEL INFERENCE (YOLO11n)"
                        if det_status.available
                        else "FRAME EXTRACTED — DETECTOR UNAVAILABLE"
                    ),
                    badge_color=(134, 239, 172) if det_status.available else (110, 180, 255),
                )
                jpg_bytes = encode_frame_jpeg(annotated, max_dim=800)

                raw_in = {
                    "frame_id": ef.frame_id,
                    "timestamp": ef.timestamp,
                    "location": assigned_zone,
                    "latitude": None,
                    "longitude": None,
                    "altitude": None,
                    "description": (
                        f"Real frame extracted at +{ef.offset_seconds:.2f}s ({len(det_dicts)} YOLO detections)."
                        if not infer_err
                        else f"Frame extracted at +{ef.offset_seconds:.2f}s. Detector note: {infer_err}"
                    ),
                    "detections": det_dicts,
                    "input_source": "media",
                }
                state = graph.invoke(
                    {
                        **state,
                        "frame_index": idx,
                        "raw_input": raw_in,
                        "image_bytes": jpg_bytes,
                        "image_path": None,
                        "session_complete": (idx == len(frames_iter) - 1),
                    }
                )
                preview.image(
                    jpg_bytes,
                    caption=f"{ef.frame_id} (+{ef.offset_seconds:.2f}s) — {len(det_dicts)} objects",
                    use_column_width=True,
                )
                processed += 1
                progress.progress((idx + 1) / total)

            st.session_state["last_media_result"] = {
                "session_id": sid,
                "processed": processed,
                "summary": state.get("session_summary") or "Saved to database.",
                "mode_label": "YOLO11n + ByteTrack" if use_tracking else "YOLO11n per-frame predict()",
                "conf": float(conf_thresh),
                "start_ts": clip_start_ts.strftime("%Y-%m-%d %H:%M:%S"),
            }
            st.rerun()
        finally:
            if temp_video_path and temp_video_path.exists():
                temp_video_path.unlink(missing_ok=True)

    last_m = st.session_state.get("last_media_result")
    if last_m:
        st.caption(
            f"Mode: **{last_m['mode_label']}** · Confidence: `{last_m['conf']:.2f}` · "
            f"Start time: `{last_m['start_ts']}`"
        )
        st.success(
            f"Completed processing {last_m['processed']} frame(s) under session "
            f"`{last_m['session_id']}` (now available in sidebar **Session Scope**). "
            f"Summary: {last_m['summary']}"
        )
