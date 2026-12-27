from __future__ import annotations

import time

import streamlit as st
import streamlit.components.v1 as components

from assistant.query_engine import answer_question
from database.repository import SentinelRepository
from providers.base import BaseAIProvider

QUICK_QUESTIONS = [
    "What objects were in the video?",
    "How many vehicles entered today?",
    "Did anyone enter the restricted zone?",
    "Show all truck events.",
    "Was there suspicious activity after midnight?",
    "How long did the person stay near the main gate?",
    "Show critical alerts.",
    "Summarize this monitoring session.",
]


def render_assistant(
    repo: SentinelRepository,
    selected_session_id: str | None,
    provider: BaseAIProvider,
    external_ai_enabled: bool,
) -> None:
    st.caption(
        "Smart 2-tier routing: **property/event/alert questions** always query the **database strictly**; "
        "**general/regulatory/SOP questions** route to **Web Search** (labeled separately — never used for alerts)."
    )
    web_routing_on = st.toggle(
        "Enable Smart Web Search Routing (for non-database / regulatory questions)",
        value=True,
        key="assistant_web_routing",
    )

    if "assistant_history" not in st.session_state:
        st.session_state["assistant_history"] = []

    st.markdown(
        "<style>"
        "[data-testid='stHorizontalBlock'] [data-testid='stButton'] button {min-height: 56px;}"
        "#sentinel-latest-answer {scroll-margin-top: 84px;}"
        "</style>",
        unsafe_allow_html=True,
    )
    hdr_c1, hdr_c2 = st.columns([4, 1])
    with hdr_c1:
        st.markdown("**Quick Investigations**")
    clear_slot = hdr_c2.empty()
    chosen_quick: str | None = None
    for row_start in range(0, len(QUICK_QUESTIONS), 4):
        row_cols = st.columns(4)
        for offset, qq in enumerate(QUICK_QUESTIONS[row_start : row_start + 4]):
            with row_cols[offset]:
                if st.button(qq, key=f"qq_{row_start + offset}", use_container_width=True):
                    chosen_quick = qq

    st.caption("**Try External Knowledge Routing (`ROUTE: WEB SEARCH`):**")
    wc1, wc2 = st.columns(2)
    with wc1:
        if st.button("🌐 What is ByteTrack tracking?", key="wq_bytetrack", use_container_width=True):
            chosen_quick = "What is ByteTrack tracking?"
    with wc2:
        if st.button("🌐 DGCA drone rules in India", key="wq_dgca", use_container_width=True):
            chosen_quick = "DGCA drone rules in India"

    # Process any quick-button click or previously submitted form question
    pending_q = st.session_state.pop("_pending_assistant_q", None)
    active_q = chosen_quick or pending_q

    scrolled_to_answer = False
    if active_q:
        ans = answer_question(
            repository=repo,
            question=active_q,
            session_id=selected_session_id,
            provider=provider,
            external_ai_enabled=external_ai_enabled,
            web_search_enabled=web_routing_on,
        )
        st.session_state["assistant_history"].append(ans.model_dump(mode="json"))
        scrolled_to_answer = True

    history = st.session_state["assistant_history"]
    if history:
        if clear_slot.button("Clear Chat", key="clear_assistant_chat", use_container_width=True):
            st.session_state["assistant_history"] = []
            st.rerun()

        st.divider()
        for idx, msg in enumerate(history):
            if idx == len(history) - 1:
                st.markdown('<div id="sentinel-latest-answer"></div>', unsafe_allow_html=True)
            with st.chat_message("user"):
                st.write(msg["question"])
            with st.chat_message("assistant"):
                route = msg.get("route", "database")
                if route == "web_search":
                    st.markdown(
                        "<span class='pill pill-cyan'>ROUTE: WEB SEARCH</span> "
                        "<span class='pill pill-slate'>EXTERNAL REFERENCE</span>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        "<span class='pill pill-green'>ROUTE: DATABASE</span>",
                        unsafe_allow_html=True,
                    )
                st.write(msg["answer"])
                st.caption(
                    f"Intent: `{msg['intent']}` · Sources/Evidence: **{msg['evidence_count']}** · "
                    f"Provider: `{msg['provider_used']}`"
                )
                if msg.get("warning"):
                    st.warning(f"Notice: {msg['warning']}")
                if msg.get("web_sources"):
                    with st.expander(f"Web Sources ({len(msg['web_sources'])})"):
                        for src in msg["web_sources"]:
                            st.markdown(f"- [{src['title']}]({src['url']}) — {src['snippet']}")
                elif msg.get("evidence_records"):
                    with st.expander(f"Inspect Retrieved Database Evidence ({len(msg['evidence_records'])})"):
                        st.json(msg["evidence_records"][:10])

    # Bottom-placed follow-up form (does NOT pin scroll on tab switch like st.chat_input!)
    with st.form("assistant_question_form", clear_on_submit=True):
        in_col, btn_col = st.columns([4.2, 1.3])
        with in_col:
            prompt = st.text_input(
                "Ask a follow-up question",
                placeholder="Ask a question (e.g. 'What happened at Warehouse?', 'Track VEH-001', 'Any fire?')...",
                label_visibility="collapsed",
            )
        with btn_col:
            submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

    if submitted and prompt.strip():
        st.session_state["_pending_assistant_q"] = prompt.strip()
        st.rerun()

    if scrolled_to_answer:
        nonce = time.time_ns()
        components.html(
            f"""
            <!-- scroll-to-answer-{nonce} -->
            <script>
            (function() {{
                function goToAnswer() {{
                    try {{
                        const target = window.parent.document.getElementById('sentinel-latest-answer');
                        if (target) {{
                            target.scrollIntoView({{behavior: 'smooth', block: 'start'}});
                        }}
                    }} catch (e) {{}}
                }}
                requestAnimationFrame(goToAnswer);
                [80, 220].forEach(ms => setTimeout(goToAnswer, ms));
            }})();
            </script>
            """,
            height=0,
            width=0,
        )
