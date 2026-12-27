from __future__ import annotations

import streamlit as st

from config.settings import (
    PROVIDER_ENV_KEYS,
    PROVIDER_MODEL_OPTIONS,
    get_env_api_key,
    load_security_rules,
)
from database.base import DatabaseManager
from providers.factory import create_provider


def render_settings(db_manager: DatabaseManager) -> None:
    st.markdown("### 1. AI Provider Settings (Optional External AI)")
    st.caption(
        "Built-in Python reasoning is the default and requires zero API keys. "
        "Session-entered keys live only in memory and are NEVER persisted to the database or logged."
    )

    provider_labels = {
        "builtin": "Built-in Python (Default — No Key Required)",
        "gemini": "Google Gemini API",
        "openai": "OpenAI API",
        "anthropic": "Anthropic Claude API",
    }

    current_provider = st.session_state.get("selected_provider", "builtin")
    chosen_key = st.selectbox(
        "Select Provider",
        options=list(provider_labels.keys()),
        format_func=lambda k: provider_labels[k],
        index=list(provider_labels.keys()).index(current_provider),
    )

    models = PROVIDER_MODEL_OPTIONS.get(chosen_key, [""])
    chosen_model = st.selectbox("Select Model", options=models)

    session_key_input = ""
    if chosen_key != "builtin":
        env_var = PROVIDER_ENV_KEYS[chosen_key]
        has_env = bool(get_env_api_key(chosen_key))
        st.caption(
            f"Environment/Secret `{env_var}`: **{'Detected' if has_env else 'Not set'}**"
        )
        session_key_input = st.text_input(
            f"Session-only API Key for {chosen_key.title()} (optional override)",
            type="password",
            value=st.session_state.get(f"session_key_{chosen_key}", ""),
            help="Stored only in st.session_state for this browser session.",
        )
        st.session_state[f"session_key_{chosen_key}"] = session_key_input

        enable_ext = st.checkbox(
            "Enable external AI for descriptions, summaries & NL phrasing",
            value=bool(st.session_state.get("external_ai_enabled", False)),
            help="Never used for deterministic security alert decisions.",
        )
    else:
        enable_ext = False

    b1, b2 = st.columns(2)
    with b1:
        if st.button("🔌 Validate & Test Connection", type="primary", use_container_width=True):
            cand = create_provider(
                provider_name=chosen_key,
                model_name=chosen_model,
                api_key=session_key_input or None,
            )
            status = cand.test_connection()
            st.session_state["provider_status"] = status.model_dump()
            if status.connected:
                st.session_state["selected_provider"] = chosen_key
                st.session_state["selected_model"] = chosen_model
                st.session_state["external_ai_enabled"] = (chosen_key != "builtin") and enable_ext
                st.success(f"{status.status_label}: {status.message}")
            else:
                st.session_state["external_ai_enabled"] = False
                st.error(f"{status.status_label}: {status.message}")
    with b2:
        if st.button("↺ Revert to Built-in Python", use_container_width=True):
            st.session_state["selected_provider"] = "builtin"
            st.session_state["selected_model"] = PROVIDER_MODEL_OPTIONS["builtin"][0]
            st.session_state["external_ai_enabled"] = False
            st.session_state["provider_status"] = create_provider("builtin").validate_config().model_dump()
            st.success("Active provider reverted to Built-in Python.")
            st.rerun()

    p_stat = st.session_state.get("provider_status") or create_provider("builtin").validate_config().model_dump()
    st.info(
        f"**Current Status:** `{p_stat['status_label']}`  ·  "
        f"Provider: `{p_stat['provider']}`  ·  Model: `{p_stat['model_name']}`  ·  "
        f"External AI Active: `{st.session_state.get('external_ai_enabled', False)}`"
    )

    st.divider()
    st.markdown("### 2. Security Rule Thresholds (Deterministic Engine)")
    rules_cfg = load_security_rules()
    default_loit = float(rules_cfg.rules["LOITERING"].duration_threshold_seconds)
    loit_val = st.slider(
        "Loitering Threshold — Main Gate (seconds)",
        min_value=10.0,
        max_value=120.0,
        value=float(st.session_state.get("loitering_override", default_loit)),
        step=5.0,
    )
    st.session_state["loitering_override"] = loit_val

    with st.expander("View Active YAML Rule Definitions"):
        st.json({k: v.model_dump() for k, v in rules_cfg.rules.items()})

    st.divider()
    st.markdown("### 3. Database Health & Persistence")
    if st.button("Run Database Health Check"):
        health = db_manager.health_check()
        if health["healthy"]:
            st.success(
                f"Connected to **{health['target']}** in `{health['latency_ms']} ms`. "
                f"Applied migrations: `{', '.join(health['migrations'])}`"
            )
        else:
            st.error(f"Database unhealthy: {health.get('error')}")
    else:
        health = db_manager.health_check()
        st.caption(
            f"Target: **{health.get('target', health.get('provider'))}** · "
            f"Migrations: `{', '.join(health.get('migrations', []))}`"
        )

    st.divider()
    st.markdown("### 4. Demo Data Management")
    from database.repository import SentinelRepository

    repo_mgmt = SentinelRepository(db_manager)
    sessions_list = repo_mgmt.list_sessions(limit=50)
    if sessions_list:
        del_map = {f"{s['session_id']} — {s['session_name']}": s["session_id"] for s in sessions_list}
        dc1, dc2 = st.columns([3, 1])
        with dc1:
            sel_del = st.selectbox("Select Session to Delete", list(del_map.keys()))
        with dc2:
            st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
            if st.button("Delete Session", use_container_width=True):
                repo_mgmt.delete_session(del_map[sel_del])
                st.success(f"Deleted `{del_map[sel_del]}`.")
                st.rerun()

    confirm_clear = st.checkbox("Confirm clearing ALL recorded sessions, frames, events, and alerts")
    if st.button("🗑 Clear All Demo Data", disabled=not confirm_clear):
        removed = repo_mgmt.clear_all_data()
        for k in [key for key in st.session_state.keys() if key.startswith("_replay_media_")]:
            del st.session_state[k]
        st.success(f"Cleared {removed} session(s). Use Overview → Load Demo Data to re-seed cleanly.")
        st.rerun()
