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


class _ScenarioStagingRepo:
    """In-memory staging repository for a single scenario during LangGraph seeding.

    Allows every frame to pass through the genuine 13-node LangGraph workflow
    (including generate_session_summary) without paying 40-50 remote DB roundtrips
    per scenario on Neon PostgreSQL. Flushed atomically via bulk_save_session_bundle.
    """

    def __init__(self) -> None:
        self.sessions: dict[str, dict] = {}
        self.frames: dict[str, dict] = {}
        self.detections: dict[str, dict] = {}
        self.events: dict[str, dict] = {}
        self.alerts: dict[str, dict] = {}

    def upsert_session(self, **kwargs) -> dict:
        sid = kwargs["session_id"]
        cur = self.sessions.get(sid, {"session_id": sid, "metadata_json": {}})
        for k, v in kwargs.items():
            if v is not None or k not in cur:
                cur[k] = v
        self.sessions[sid] = cur
        return cur

    def get_session(self, session_id: str) -> dict | None:
        return self.sessions.get(session_id)

    def save_frame(self, frame: dict) -> None:
        fid = frame["frame_id"]
        if fid not in self.frames:
            self.frames[fid] = dict(frame)
        else:
            self.frames[fid].update(
                {k: v for k, v in frame.items() if k in ("description", "image_path", "description_provider") and v is not None}
            )

    def save_detections(self, detections: list[dict]) -> None:
        for d in detections:
            self.detections.setdefault(d["detection_id"], dict(d))

    def upsert_event(self, evt: dict) -> None:
        eid = evt["event_id"]
        self.events[eid] = dict(evt)

    def save_alert(self, alert: dict) -> bool:
        aid = alert["alert_id"]
        if aid in self.alerts:
            return False
        self.alerts[aid] = dict(alert)
        return True

    def search_frames(self, session_id: str | None = None, limit: int = 1000, **_kw) -> list[dict]:
        rows = [f for f in self.frames.values() if not session_id or f["session_id"] == session_id]
        return rows[:limit]

    def get_detections(self, session_id: str | None = None) -> list[dict]:
        out = []
        for d in self.detections.values():
            f = self.frames.get(d["frame_id"])
            if not f:
                continue
            if session_id and f["session_id"] != session_id:
                continue
            out.append({**d, "timestamp": f["timestamp"], "location": f.get("location"), "session_id": f["session_id"], "input_source": f.get("input_source", "synthetic")})
        return out

    def list_events(self, session_id: str | None = None, limit: int = 1000, **_kw) -> list[dict]:
        rows = [e for e in self.events.values() if not session_id or e["session_id"] == session_id]
        return rows[:limit]

    def list_alerts(self, session_id: str | None = None, limit: int = 1000, **_kw) -> list[dict]:
        out = []
        for a in self.alerts.values():
            if session_id:
                ev = self.events.get(a["event_id"])
                if not ev or ev["session_id"] != session_id:
                    continue
            out.append(a)
        return out[:limit]


def _seed_all_scenarios(repo: SentinelRepository, storage) -> tuple[int, list[str]]:
    scenarios = build_all_scenarios()
    rules_cfg = load_security_rules()
    rule_engine = SecurityRuleEngine(rules_cfg)
    provider = create_provider("builtin")

    prog = st.sidebar.progress(0.0, text="Seeding 12 scenarios...")
    seeded_count = 0
    errors_out: list[str] = []

    for s_idx, scn in enumerate(scenarios):
        sid = f"SEED-{scn.scenario_id}"
        prog.progress(s_idx / len(scenarios), text=f"Processing {scn.scenario_id} ({s_idx+1}/12)...")
        try:
            staging = _ScenarioStagingRepo()
            staging.upsert_session(
                session_id=sid,
                session_name=f"{scn.scenario_id}: {scn.name}",
                input_mode="synthetic",
                processing_status="RUNNING",
                started_at=scn.start_time,
                metadata_json={"scenario_id": scn.scenario_id, "seeded": True},
            )
            deps = SentinelRuntimeDeps(
                repository=staging,  # type: ignore[arg-type]
                storage=storage,
                provider=provider,
                rule_engine=rule_engine,
                external_ai_enabled=False,
            )
            graph = build_sentinel_graph(deps)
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
            repo.bulk_save_session_bundle(
                session_data=staging.sessions[sid],
                frames=list(staging.frames.values()),
                detections=list(staging.detections.values()),
                events=list(staging.events.values()),
                alerts=list(staging.alerts.values()),
            )
            seeded_count += 1
        except Exception as exc:
            errors_out.append(f"{sid}: {type(exc).__name__}: {exc}")
        prog.progress((s_idx + 1) / len(scenarios), text=f"Seeded {scn.scenario_id} ({s_idx+1}/12)")
    prog.empty()
    return seeded_count, errors_out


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
            seeded_count, seed_errors = _seed_all_scenarios(repo, storage)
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

    if "_seed_feedback" in st.session_state:
        kind, msg = st.session_state.pop("_seed_feedback")
        if kind == "success":
            st.success(msg)
        else:
            st.warning(msg)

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
