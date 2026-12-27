from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

SEVERITY_COLORS: dict[str, str] = {
    "CRITICAL": "#EF4444",
    "HIGH": "#F97316",
    "MEDIUM": "#F59E0B",
    "LOW": "#38BDF8",
    "NONE": "#64748B",
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 3.6rem !important;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        /* Zero out hidden scroll-reset component iframe space without blocking script execution */
        iframe[height="0"] {
            position: fixed !important;
            width: 0 !important;
            height: 0 !important;
            border: 0 !important;
            opacity: 0 !important;
            pointer-events: none !important;
        }
        [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(iframe[height="0"]),
        [data-testid="stVerticalBlock"] > div:has(> iframe[height="0"]) {
            position: absolute !important;
            width: 0 !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            pointer-events: none !important;
        }
        header[data-testid="stHeader"] {
            background: #0B1020 !important;
        }
        [data-testid="stSidebar"] {
            background-color: #0D1426;
            border-right: 1px solid #1E293B;
        }
        .sentinel-header {
            background: linear-gradient(135deg, #0F172A 0%, #111D38 60%, #0C2338 100%);
            border: 1px solid #254770;
            border-radius: 14px;
            padding: 0.95rem 1.3rem;
            margin-top: 0.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
            box-sizing: border-box;
            width: 100%;
            overflow: hidden;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.65rem 1.2rem;
        }
        .sentinel-header > div:first-child {
            min-width: 0;
            flex: 1 1 300px;
        }
        .sentinel-header > div:last-child {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.4rem;
            flex: 0 1 auto;
        }
        .sentinel-header .pill {
            margin-right: 0;
        }
        .sentinel-title {
            font-size: 1.48rem;
            font-weight: 700;
            color: #F1F5F9;
            margin: 0;
            line-height: 1.2;
            letter-spacing: -0.01em;
        }
        .sentinel-subtitle {
            color: #94A3B8;
            font-size: 0.85rem;
            line-height: 1.35;
            margin: 0.2rem 0 0 0;
        }
        .kpi-card {
            background: #131B2E;
            border: 1px solid #1E2D4A;
            border-radius: 12px;
            padding: 0.85rem 0.85rem;
            min-height: 112px;
            box-sizing: border-box;
        }
        .kpi-label {
            color: #94A3B8;
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            line-height: 1.25;
            margin-bottom: 0.35rem;
            white-space: normal;
            overflow-wrap: normal;
            word-break: normal;
        }
        .kpi-value {
            color: #F8FAFC;
            font-size: 1.85rem;
            font-weight: 700;
            line-height: 1.1;
        }
        .kpi-sub {
            color: #64748B;
            font-size: 0.72rem;
            margin-top: 0.35rem;
            line-height: 1.25;
            white-space: normal;
            overflow-wrap: normal;
            word-break: normal;
        }
        .pill {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-right: 0.35rem;
            border: 1px solid transparent;
            white-space: nowrap;
        }
        .pill-cyan { background: rgba(0,212,255,0.12); color: #38BDF8; border-color: rgba(56,189,248,0.4); }
        .pill-amber { background: rgba(245,158,11,0.14); color: #FCD34D; border-color: rgba(245,158,11,0.45); }
        .pill-green { background: rgba(34,197,94,0.14); color: #86EFAC; border-color: rgba(34,197,94,0.4); }
        .pill-red { background: rgba(239,68,68,0.16); color: #FCA5A5; border-color: rgba(239,68,68,0.5); }
        .pill-orange { background: rgba(249,115,22,0.16); color: #FDBA74; border-color: rgba(249,115,22,0.45); }
        .pill-slate { background: rgba(100,116,139,0.2); color: #CBD5E1; border-color: rgba(100,116,139,0.4); }
        .alert-card {
            background: #131B2E;
            border: 1px solid #1E2D4A;
            border-left-width: 4px;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.7rem;
        }
        .info-panel {
            background: #10182B;
            border: 1px solid #1E2D4A;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.7rem;
        }
        button[kind="primary"],
        button[kind="primaryFormSubmit"],
        button[kind="primary"] p,
        button[kind="primaryFormSubmit"] p,
        [data-testid="stDownloadButton"] button[kind="primary"],
        [data-testid="stDownloadButton"] button[kind="primary"] p {
            color: #0B1020 !important;
            font-weight: 700 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def severity_pill(severity: str) -> str:
    sev = (severity or "NONE").upper()
    cls_map = {
        "CRITICAL": "pill-red",
        "HIGH": "pill-orange",
        "MEDIUM": "pill-amber",
        "LOW": "pill-cyan",
        "NONE": "pill-slate",
    }
    return f'<span class="pill {cls_map.get(sev, "pill-slate")}">{sev}</span>'


def provenance_pill(source: str) -> str:
    s = (source or "synthetic").lower()
    if s == "synthetic":
        return '<span class="pill pill-amber">SYNTHETIC</span>'
    if s in ("media", "yolo11n", "real"):
        return '<span class="pill pill-green">REAL MODEL</span>'
    if "rule" in s:
        return '<span class="pill pill-cyan">RULE-DERIVED</span>'
    return f'<span class="pill pill-slate">{source.upper()}</span>'


def kpi_card(label: str, value: str | int, sub: str = "", accent: str = "#F8FAFC") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{accent};">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_dark(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131B2E",
        plot_bgcolor="#0E1525",
        height=height,
        margin=dict(l=32, r=20, t=48, b=92),
        title=dict(x=0.02, y=0.96, font=dict(size=14, color="#E2E8F0")),
        font=dict(color="#CBD5E1", size=12),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.34,
            xanchor="center",
            x=0.5,
            title_text="",
        ),
    )
    return fig
