from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from agents.graph import build_sentinel_graph
from agents.nodes import SentinelRuntimeDeps
from config.settings import PROVIDER_MODEL_OPTIONS, load_security_rules, load_settings
from dashboard.alerts import render_alerts
from dashboard.assistant_ui import render_assistant
from dashboard.events import render_events
from dashboard.experiments_ui import render_experiments
from dashboard.explorer import render_explorer
from dashboard.monitoring import render_monitoring
from dashboard.overview import render_overview
from dashboard.settings import render_settings
from dashboard.summary_ui import render_summary
from dashboard.theme import inject_css
from database.base import DatabaseManager
from database.repository import SentinelRepository
from events.rule_engine import SecurityRuleEngine
from providers.factory import create_provider
from simulation.frame_renderer import render_synthetic_frame_bytes
from simulation.scenarios import build_all_scenarios
from storage.local_storage import LocalTempStorage
from storage.supabase_storage import SupabaseStorageAdapter
from vision.detector import YOLO11Detector

st.set_page_config(
    page_title="FlytBase Sentinel — Agentic Drone Security Analyst",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()


@st.cache_resource
def get_db_manager() -> DatabaseManager:
    settings = load_settings()
    mgr = DatabaseManager(settings=settings)
    mgr.run_migrations()
    return mgr


@st.cache_resource
def get_detector() -> YOLO11Detector:
    settings = load_settings()
    return YOLO11Detector(
        model_name=settings.vision.model_name,
        confidence_threshold=settings.vision.confidence_threshold,
        target_classes=set(settings.vision.target_classes),
    )


@st.cache_resource
def get_storage():
    settings = load_settings()
    if settings.supabase_url and settings.supabase_key:
        try:
            return SupabaseStorageAdapter(
                supabase_url=settings.supabase_url,
                supabase_key=settings.supabase_key,
                bucket=settings.supabase_bucket,
            )
        except Exception:
            pass
    return LocalTempStorage()


def _seed_all_scenarios(repo: SentinelRepository, storage) -> None:
    scenarios = build_all_scenarios()
    rules_cfg = load_security_rules()
    rule_engine = SecurityRuleEngine(rules_cfg)
    provider = create_provider("builtin")
    deps = SentinelRuntimeDeps(
        repository=repo,
        storage=storage,
        provider=provider,
        rule_engine=rule_engine,
        external_ai_enabled=False,
    )
    graph = build_sentinel_graph(deps)

    prog = st.sidebar.progress(0.0, text="Seeding 12 scenarios...")
    for s_idx, scn in enumerate(scenarios):
        sid = f"SEED-{scn.scenario_id}"
        repo.upsert_session(
            session_id=sid,
            session_name=f"{scn.scenario_id}: {scn.name}",
            input_mode="synthetic",
            processing_status="RUNNING",
            started_at=scn.start_time,
            metadata_json={"scenario_id": scn.scenario_id, "seeded": True},
        )
        state = {
            "session_id": sid,
            "session_name": f"{scn.scenario_id}: {scn.name}",
            "input_mode": "synthetic",
            "tracked_entities_snapshot": {},
            "event_manager_snapshot": {},
            "alert_manager_snapshot": {},
            "detection_history": [],
            "errors": [],
        }
        for idx, frame in enumerate(scn.frames):
            img_bytes = render_synthetic_frame_bytes(frame)
            state = graph.invoke(
                {
                    **state,
                    "frame_index": idx,
                    "raw_input": frame.model_dump(),
                    "image_bytes": img_bytes,
                    "image_path": None,
                    "session_complete": idx == len(scn.frames) - 1,
                }
            )
        prog.progress((s_idx + 1) / len(scenarios), text=f"Seeded {scn.scenario_id} ({s_idx+1}/12)")
    prog.empty()


def main() -> None:
    settings = load_settings()
    try:
        db_manager = get_db_manager()
        repo = SentinelRepository(db_manager)
        db_health = db_manager.health_check()
    except Exception as exc:
        st.error(
            f"Database initialization failed ({type(exc).__name__}: {exc}). "
            "Check DATABASE_URL or remove it to fall back to local SQLite."
        )
        st.stop()

    storage = get_storage()
    detector = get_detector()

    # Initialize provider state safely (zero-key built-in default)
    if "selected_provider" not in st.session_state:
        st.session_state["selected_provider"] = "builtin"
        st.session_state["selected_model"] = PROVIDER_MODEL_OPTIONS["builtin"][0]
        st.session_state["external_ai_enabled"] = False
        st.session_state["provider_status"] = create_provider("builtin").validate_config().model_dump()

    sel_prov = st.session_state["selected_provider"]
    sel_model = st.session_state["selected_model"]
    ext_enabled = bool(st.session_state.get("external_ai_enabled", False))
    session_api_key = st.session_state.get(f"session_key_{sel_prov}") if sel_prov != "builtin" else None
    active_provider = create_provider(sel_prov, model_name=sel_model, api_key=session_api_key)
    p_stat = st.session_state.get("provider_status") or {}

    # Sidebar Navigation
    with st.sidebar:
        st.markdown("## 🛡️ FlytBase Sentinel")
        st.caption("Agentic Drone Security Analyst")

        nav = st.radio(
            "Navigation",
            [
                "Overview",
                "Live Monitoring",
                "Event Timeline",
                "Security Alerts",
                "Frame Explorer",
                "AI Assistant",
                "Session Summary",
                "Experiments",
                "Settings",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        sessions = repo.list_sessions(limit=50)
        session_options = {"ALL — All Recorded Sessions": None}
        for s in sessions:
            session_options[f"{s['session_id']} ({s['input_mode']})"] = s["session_id"]
        chosen_sess_label = st.selectbox("Session Scope", list(session_options.keys()))
        selected_session_id = session_options[chosen_sess_label]

        st.divider()
        if st.button("⚡ Seed All 12 Scenarios (134 frames)", use_container_width=True):
            _seed_all_scenarios(repo, storage)
            st.success("Seeded 12 synthetic scenarios through LangGraph.")
            st.rerun()

        st.divider()
        st.caption(
            f"DB: **{db_health.get('provider', 'sqlite').upper()}** "
            f"({'● OK' if db_health.get('healthy') else '● ERR'})\n\n"
            f"Storage: `{storage.provider_name}`\n\n"
            f"AI: `{active_provider.provider_name}` ({p_stat.get('status_label', 'Active')})"
        )

    # Auto-scroll main viewport to top whenever the user switches sidebar tabs
    # Unique comment forces Streamlit to remount the component iframe on every switch,
    # and we reset EVERY non-sidebar scrollable element + scroll header into view.
    if st.session_state.get("_prev_nav") != nav:
        import time as _t

        st.session_state["_prev_nav"] = nav
        nonce = _t.time_ns()
        components.html(
            f"""
            <!-- sentinel-scroll-reset-{nav}-{nonce} -->
            <script>
            (function() {{
                function scrollAllToTop() {{
                    try {{
                        const doc = window.parent.document;
                        const sidebar = doc.querySelector('[data-testid="stSidebar"]');
                        doc.querySelectorAll('*').forEach(el => {{
                            if (el.scrollTop > 0 && !(sidebar && sidebar.contains(el))) {{
                                el.scrollTop = 0;
                            }}
                        }});
                        if (doc.documentElement) doc.documentElement.scrollTop = 0;
                        if (doc.body) doc.body.scrollTop = 0;
                        window.parent.scrollTo(0, 0);
                    }} catch (e) {{}}
                }}
                scrollAllToTop();
                requestAnimationFrame(scrollAllToTop);
                [50, 150, 300, 500].forEach(ms => setTimeout(scrollAllToTop, ms));
            }})();
            </script>
            """,
            height=0,
            width=0,
        )

    # Top Header Banner
    db_pill_cls = "pill-green" if db_health.get("healthy") else "pill-red"
    ai_pill_cls = "pill-cyan" if ext_enabled else "pill-slate"
    st.markdown(
        f"""
        <div class="sentinel-header">
            <div>
                <div class="sentinel-title">FlytBase Sentinel — {nav}</div>
                <div class="sentinel-subtitle">
                    Stateful LangGraph Orchestration · Deterministic Security Rules · Persistent Frame Indexing
                </div>
            </div>
            <div>
                <span class="pill {db_pill_cls}">DB: {db_health.get('provider', 'sqlite').upper()}</span>
                <span class="pill {ai_pill_cls}">AI: {active_provider.provider_name.upper()}</span>
                <span class="pill pill-amber">ZERO-KEY READY</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    loit_override = st.session_state.get("loitering_override")

    if nav == "Overview":
        render_overview(
            repo,
            selected_session_id,
            db_health,
            p_stat.get("status_label", "Active"),
            active_provider.provider_name,
            on_seed_callback=lambda: _seed_all_scenarios(repo, storage),
        )
    elif nav == "Live Monitoring":
        render_monitoring(
            repo,
            storage,
            active_provider,
            ext_enabled,
            settings,
            detector,
            loit_override,
            selected_session_id=selected_session_id,
        )
    elif nav == "Event Timeline":
        render_events(repo, selected_session_id)
    elif nav == "Security Alerts":
        render_alerts(repo, selected_session_id, storage=storage)
    elif nav == "Frame Explorer":
        render_explorer(repo, storage, selected_session_id)
    elif nav == "AI Assistant":
        render_assistant(repo, selected_session_id, active_provider, ext_enabled)
    elif nav == "Session Summary":
        render_summary(repo, selected_session_id, active_provider, ext_enabled)
    elif nav == "Experiments":
        render_experiments()
    elif nav == "Settings":
        render_settings(db_manager)


if __name__ == "__main__":
    main()
