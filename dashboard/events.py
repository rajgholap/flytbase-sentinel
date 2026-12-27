from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.theme import SEVERITY_COLORS, apply_plotly_dark, severity_pill
from database.repository import SentinelRepository


def render_events(repo: SentinelRepository, selected_session_id: str | None) -> None:
    events = repo.list_events(session_id=selected_session_id, limit=500)
    if not events:
        st.info("No consolidated events recorded yet for this scope.")
        return

    df = pd.DataFrame(events)
    df["first_seen"] = pd.to_datetime(df["first_seen"])
    df["last_seen"] = pd.to_datetime(df["last_seen"])

    c1, c2, c3 = st.columns(3)
    with c1:
        sev_filter = st.multiselect(
            "Severity", sorted(df["severity"].unique().tolist()), default=[]
        )
    with c2:
        zone_filter = st.multiselect(
            "Location", sorted(df["location"].fillna("Unknown").unique().tolist()), default=[]
        )
    with c3:
        type_filter = st.multiselect(
            "Event Type", sorted(df["event_type"].unique().tolist()), default=[]
        )

    fdf = df.copy()
    if sev_filter:
        fdf = fdf[fdf["severity"].isin(sev_filter)]
    if zone_filter:
        fdf = fdf[fdf["location"].fillna("Unknown").isin(zone_filter)]
    if type_filter:
        fdf = fdf[fdf["event_type"].isin(type_filter)]

    # Ensure visible minimum bar width proportional to overall timeline span
    plot_df = fdf.copy()
    span_s = max(60.0, (plot_df["last_seen"].max() - plot_df["first_seen"].min()).total_seconds())
    min_bar_s = max(12.0, span_s * 0.015)
    plot_df["plot_end"] = plot_df.apply(
        lambda r: r["first_seen"] + pd.Timedelta(seconds=min_bar_s)
        if (r["last_seen"] - r["first_seen"]).total_seconds() < min_bar_s
        else r["last_seen"],
        axis=1,
    )
    if not plot_df.empty:
        fig = px.timeline(
            plot_df,
            x_start="first_seen",
            x_end="plot_end",
            y="tracking_id",
            hover_data=["event_id", "event_type", "location", "duration", "status"],
            color="severity",
            color_discrete_map=SEVERITY_COLORS,
            title="Consolidated Event Timeline",
            labels={"tracking_id": "Entity ID"},
        )
        fig.update_yaxes(autorange="reversed")
        apply_plotly_dark(fig, height=380)
        st.plotly_chart(fig, use_container_width=True)

    display_cols = [
        "event_id",
        "event_type",
        "tracking_id",
        "location",
        "first_seen",
        "last_seen",
        "duration",
        "severity",
        "status",
    ]
    display_df = fdf[display_cols].rename(
        columns={
            "event_id": "Event ID",
            "event_type": "Type",
            "tracking_id": "Entity",
            "location": "Zone",
            "first_seen": "First Seen",
            "last_seen": "Last Seen",
            "duration": "Dur (s)",
            "severity": "Severity",
            "status": "Status",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("#### Formatted Activity Log")
    log_lines = [
        f"- `{r['first_seen'].strftime('%H:%M:%S')}` — **{r['tracking_id']}** ({r['event_type'].replace('_', ' ').title()}) "
        f"spotted at **{r['location']}**, duration {r['duration']:.0f}s."
        for _, r in fdf.head(20).iterrows()
    ]
    st.markdown("\n".join(log_lines))

    st.markdown("#### Event Evidence Details")
    for _, row in fdf.head(20).iterrows():
        with st.expander(
            f"{row['event_id']} — {row['event_type']} ({row['tracking_id']}) @ {row['location']} [{row['severity']}]"
        ):
            st.markdown(
                f"{severity_pill(row['severity'])} "
                f"Status: `{row['status']}` · Duration: **{row['duration']:.0f}s** · "
                f"Frames: `{len(row['evidence_frame_ids'])}`",
                unsafe_allow_html=True,
            )
            st.write(row["description"])
            st.caption("Evidence Frame IDs: " + ", ".join(row["evidence_frame_ids"][:20]))
