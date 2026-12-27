from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from assistant.pdf_report import build_session_pdf_bytes
from assistant.summarizer import build_one_sentence_summary, build_session_summary
from dashboard.theme import kpi_card
from database.repository import SentinelRepository
from providers.base import BaseAIProvider


def render_summary(
    repo: SentinelRepository,
    selected_session_id: str | None,
    provider: BaseAIProvider,
    external_ai_enabled: bool,
) -> None:
    active_provider = provider if external_ai_enabled and provider.is_external else None
    summary_text, facts = build_session_summary(
        repository=repo,
        session_id=selected_session_id,
        provider=active_provider,
    )

    one_liner = build_one_sentence_summary(facts)
    st.markdown("### One-Sentence Summary")
    st.info(one_liner)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("People Observed", facts["people_observed"], ", ".join(facts["people_ids"][:3]) or "None", "#38BDF8")
    with c2:
        kpi_card("Vehicles Observed", facts["vehicles_observed"], ", ".join(facts["vehicle_ids"][:3]) or "None", "#22C55E")
    with c3:
        kpi_card("Security Events", facts["total_events"], f"{len(facts['important_events'])} elevated", "#A78BFA")
    with c4:
        kpi_card("Total Alerts", facts["total_alerts"], f"{facts['critical_alerts']} critical", "#EF4444")

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
    st.markdown("### Detailed Monitoring Summary")
    st.markdown(
        f'<div class="info-panel" style="font-size:0.98rem;line-height:1.55;">{summary_text}</div>',
        unsafe_allow_html=True,
    )
    prov_used = active_provider.provider_name if active_provider else "builtin"
    st.caption(
        f"Scope: **{facts['session_name']}** · Locations: {', '.join(facts['locations']) or 'None'} · "
        f"Summary Engine: `{prov_used}`"
    )

    if facts["important_events"]:
        st.markdown("#### Key Elevated Events")
        st.dataframe(pd.DataFrame(facts["important_events"]), use_container_width=True, hide_index=True)

    md_export = (
        f"# FlytBase Sentinel — Session Summary\n\n"
        f"- **Session:** {facts['session_name']} (`{facts['session_id']}`)\n"
        f"- **Frames:** {facts['total_frames']}\n"
        f"- **People Observed:** {facts['people_observed']} ({', '.join(facts['people_ids'])})\n"
        f"- **Vehicles Observed:** {facts['vehicles_observed']} ({', '.join(facts['vehicle_ids'])})\n"
        f"- **Alerts:** {facts['total_alerts']} ({facts['critical_alerts']} critical)\n"
        f"- **Locations:** {', '.join(facts['locations'])}\n\n"
        f"## Summary\n\n{summary_text}\n"
    )
    session_alerts = repo.list_alerts(session_id=selected_session_id, limit=200)
    pdf_bytes = build_session_pdf_bytes(facts, one_liner, summary_text, session_alerts)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download Incident Report (PDF)",
            data=pdf_bytes,
            file_name=f"sentinel_report_{facts['session_id']}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download Summary (Markdown)",
            data=md_export,
            file_name=f"sentinel_summary_{facts['session_id']}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "Download Facts (JSON)",
            data=json.dumps(facts, indent=2, default=str),
            file_name=f"sentinel_facts_{facts['session_id']}.json",
            mime="application/json",
            use_container_width=True,
        )
