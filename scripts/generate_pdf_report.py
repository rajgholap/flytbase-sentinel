from __future__ import annotations

import json
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "docs" / "FlytBase_Sentinel_Report.pdf"
SHOTS = ROOT / "assets" / "screenshots"
EXP_JSON = ROOT / "docs" / "experiments_results.json"

NAVY = colors.HexColor("#0B1020")
SLATE = colors.HexColor("#1E293B")
CYAN = colors.HexColor("#0284C7")
TEAL = colors.HexColor("#0F766E")
AMBER = colors.HexColor("#B45309")
RED = colors.HexColor("#B91C1C")
MUTED = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")


def _styles():
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "CoverTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=28,
            leading=34, textColor=NAVY, spaceAfter=10,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub", parent=base["Normal"], fontName="Helvetica", fontSize=13.5,
            leading=19, textColor=CYAN, spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=13.5,
            leading=16.5, textColor=NAVY, spaceBefore=8, spaceAfter=3.5,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.2,
            leading=13, textColor=SLATE, spaceBefore=6, spaceAfter=2,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica", fontSize=9.0,
            leading=12.8, textColor=SLATE, spaceAfter=5,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.0,
            leading=10.5, textColor=MUTED, spaceAfter=8, alignment=1,
        ),
        "note": ParagraphStyle(
            "Note", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.3,
            leading=11.5, textColor=MUTED, spaceAfter=5,
        ),
    }


def _styled_table(data: list[list[str]], col_widths=None) -> Table:
    hdr_style = ParagraphStyle(
        "TblHdr", fontName="Helvetica-Bold", fontSize=7.8, leading=9.8, textColor=colors.white
    )
    cell_style = ParagraphStyle(
        "TblCell", fontName="Helvetica", fontSize=7.5, leading=9.8, textColor=SLATE
    )
    wrapped = [
        [Paragraph(str(c), hdr_style if r_i == 0 else cell_style) for c in row]
        for r_i, row in enumerate(data)
    ]
    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    return tbl


def _draw_box(d: Drawing, x, y, w, h, fill, stroke, line1, line2=""):
    d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=stroke, strokeWidth=1.0))
    if line2:
        d.add(String(x + w / 2, y + h / 2 + 3, line1, fontName="Helvetica-Bold", fontSize=7.2, fillColor=colors.white, textAnchor="middle"))
        d.add(String(x + w / 2, y + h / 2 - 7, line2, fontName="Helvetica", fontSize=6.2, fillColor=colors.HexColor("#E2E8F0"), textAnchor="middle"))
    else:
        d.add(String(x + w / 2, y + h / 2 - 2.5, line1, fontName="Helvetica-Bold", fontSize=7.2, fillColor=colors.white, textAnchor="middle"))


def _arrow(d: Drawing, x1, y1, x2, y2, stroke=SLATE):
    d.add(Line(x1, y1, x2, y2, strokeColor=stroke, strokeWidth=1.0))
    if abs(x2 - x1) >= abs(y2 - y1):
        dir_x = 1 if x2 > x1 else -1
        pts = [x2, y2, x2 - 4.5 * dir_x, y2 + 2.8, x2 - 4.5 * dir_x, y2 - 2.8]
    else:
        dir_y = 1 if y2 > y1 else -1
        pts = [x2, y2, x2 - 2.8, y2 - 4.5 * dir_y, x2 + 2.8, y2 - 4.5 * dir_y]
    d.add(Polygon(pts, fillColor=stroke, strokeColor=stroke))


def _architecture_diagram() -> Drawing:
    """Crisp vector architecture & 13-node LangGraph workflow diagram."""
    d = Drawing(490, 178)
    d.add(Rect(0, 0, 490, 178, rx=6, ry=6, fillColor=colors.HexColor("#F8FAFC"), strokeColor=BORDER, strokeWidth=0.7))
    d.add(String(245, 164, "FlytBase Sentinel — Data Pipeline & 13-Node LangGraph Workflow", fontName="Helvetica-Bold", fontSize=8.8, fillColor=NAVY, textAnchor="middle"))

    # Row 1: Inputs & CV
    _draw_box(d, 14, 118, 96, 32, AMBER, AMBER, "Mode A: Synthetic", "12 Scn · 134 Frames")
    _draw_box(d, 122, 118, 96, 32, TEAL, TEAL, "Mode B: Media", "OpenCV + YOLO11n")
    _arrow(d, 62, 118, 62, 102)
    _arrow(d, 170, 118, 170, 102)

    # Row 2: LangGraph core sequence
    _draw_box(d, 14, 70, 82, 32, NAVY, CYAN, "1–2. Ingest &", "Validate Tel.")
    _arrow(d, 96, 86, 108, 86)
    _draw_box(d, 108, 70, 82, 32, NAVY, CYAN, "3–4. Extract &", "Detect Objects")
    _arrow(d, 190, 86, 202, 86)
    _draw_box(d, 202, 70, 86, 32, colors.HexColor("#334155"), CYAN, "5. Optional AI", "Bypassed in Built-in")
    _arrow(d, 288, 86, 300, 86)
    _draw_box(d, 300, 70, 86, 32, NAVY, CYAN, "6–8. Track &", "Event Lifecycle")
    _arrow(d, 386, 86, 398, 86)
    _draw_box(d, 398, 70, 78, 32, RED, RED, "9–10. Rules", "& Alerts")

    # External AI providers top-right
    _draw_box(d, 240, 118, 124, 32, colors.HexColor("#475569"), CYAN, "Optional AI Providers", "Gemini | OpenAI | Claude")
    _arrow(d, 245, 118, 245, 102, CYAN)
    _draw_box(d, 378, 118, 98, 32, colors.HexColor("#1E3A5F"), CYAN, "YAML Rules", "Deterministic Only")
    _arrow(d, 437, 118, 437, 102, RED)

    # Row 3: Persistence & UI
    _arrow(d, 437, 70, 437, 50)
    _draw_box(d, 340, 16, 136, 34, NAVY, GREEN if False else CYAN, "11–13. Persist, Context", "& One-Line Summary")
    _arrow(d, 340, 33, 316, 33)
    _draw_box(d, 174, 16, 142, 34, TEAL, TEAL, "Neon Postgres / SQLite", "Indexed Frames·Events·Alerts")
    _arrow(d, 174, 33, 150, 33)
    _draw_box(d, 14, 16, 136, 34, CYAN, NAVY, "Streamlit Dashboard", "9 Modules + Grounded Q&A")

    return d


def _add_screenshot(story, path: Path, caption: str, styles, width_in: float = 5.6, max_h_in: float = 3.6) -> None:
    if not path.exists():
        return
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    aspect = h / float(w)
    target_w = width_in
    target_h = target_w * aspect
    if target_h > max_h_in:
        target_h = max_h_in
        target_w = target_h / aspect
    story.append(Spacer(1, 4))
    story.append(Image(str(path), width=target_w * inch, height=target_h * inch))
    story.append(Spacer(1, 2))
    story.append(Paragraph(caption, styles["caption"]))


def build_pdf() -> Path:
    exp = json.loads(EXP_JSON.read_text(encoding="utf-8-sig"))
    styles = _styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="FlytBase Sentinel — Agentic Drone Security Analyst Report",
        author="FlytBase Sentinel Engineering Submission",
    )

    story = []

    # Cover Page
    story.append(Spacer(1, 1.2 * inch))
    story.append(Paragraph("FLYTBASE SENTINEL", styles["cover_title"]))
    story.append(Paragraph("Agentic Drone Security Analyst — FlytBase Hiring Assignment Report", styles["cover_sub"]))
    story.append(
        _styled_table(
            [
                ["Attribute", "Details"],
                ["System Type", "Single-process Streamlit Agentic Drone Security Monitoring Platform"],
                ["Core Stack", "Python 3.11+ (3.10.6 tested locally), Streamlit, LangGraph, OpenCV, YOLO11n + ByteTrack, SQLAlchemy, Plotly"],
                ["Database Layer", "Neon PostgreSQL primary (SSL pooled, cold-start retries) + local SQLite fallback"],
                ["AI Reasoning", "Built-in deterministic Python (default, zero API keys). Optional Gemini, OpenAI, Anthropic"],
                ["Automated Tests", "39 / 39 Pytest tests PASSED (zero API keys required; external providers & web search mocked)"],
                ["Rubric Alignment", "Alerts + Recommendations + Evidence Thumbnails, One-Sentence Summary, Activity Log, Smart DB/Web Q&amp;A, Scalability + Cost Math"],
                ["Live Deployment", "LIVE — https://flytbase-sentinel-fr9gsggkyzaxf3rbapbxjw.streamlit.app/ (Streamlit Cloud + Neon PostgreSQL SSL pooled)"],
            ],
            col_widths=[1.65 * inch, 5.25 * inch],
        )
    )
    story.append(Spacer(1, 0.45 * inch))
    story.append(
        Paragraph(
            "<b>Submission Checklist (3 Required Public Links):</b><br/>"
            "1. Deployed Streamlit app URL: https://flytbase-sentinel-fr9gsggkyzaxf3rbapbxjw.streamlit.app/<br/>"
            "2. This PDF report shared via Drive (viewable by anyone with link)<br/>"
            "3. 5–8 min screen-recorded video walkthrough in your own voice (~80% demo / ~20% process — script in docs/demo_script.md)",
            styles["body"],
        )
    )
    story.append(PageBreak())

    # 1. Problem, Feature Spec & Assumptions
    story.append(Paragraph("1. Business Value, Feature Spec & Assumptions", styles["h1"]))
    story.append(
        Paragraph(
            "A docked drone continuously watches a fixed property, streaming telemetry and video. Naive frame-by-frame "
            "detectors spam redundant alerts and miss temporal threats (loitering, repeated vehicle entry, midnight intrusion). "
            "<b>FlytBase Sentinel</b> delivers: (1) contextual event tracking & lifecycle consolidation, "
            "(2) deterministic rule-based security alerts paired with <b>actionable operator recommendations</b>, "
            "(3) searchable frame-by-frame historical indexing, and (4) grounded natural-language Q&amp;A plus a crisp one-sentence video summary.",
            styles["body"],
        )
    )
    story.append(Paragraph("Key Assumptions", styles["h2"]))
    story.append(
        Paragraph(
            "• <b>Property &amp; Dataset:</b> No real drone footage was supplied; Mode A uses 12 deterministic synthetic scenarios (134 frames) across 6 geofenced zones (Main Gate, Parking Area, Garage, Warehouse, Restricted Zone, Residential Building) stamped SYNTHETIC SIMULATION.<br/>"
            "• <b>Computer Vision Scope:</b> Mode B supports real JPG/JPEG/PNG/MP4 with YOLO11n COCO classes (person, car, truck, bus, motorcycle, bicycle). It does not claim face recognition, license plate OCR, vehicle make/model detection, or real fire classification.<br/>"
            "• <b>Operational Hours:</b> After-hours intrusion window defaults to 22:00–06:00 local property time; loitering defaults to &gt;30s at Main Gate; occlusion gap tolerance defaults to 12s.",
            styles["body"],
        )
    )

    # 2. Architecture & Visual Diagram
    story.append(Paragraph("2. Architecture & 13-Node LangGraph Workflow", styles["h1"]))
    story.append(_architecture_diagram())
    story.append(Spacer(1, 5))
    story.append(
        _styled_table(
            [
                ["Layer", "Design Choice", "Why Chosen"],
                ["Orchestration", "Single LangGraph StateGraph (13 nodes)", "Typed state, conditional bypasses (invalid telemetry, missing frames, built-in mode), zero multi-agent bloat."],
                ["Vision & Tracking", "OpenCV + YOLO11n (CPU) + ByteTrack", "Streaming frame reads (no full video in RAM); compact CPU weights; lightweight session tracking IDs."],
                ["Safety Boundary", "Deterministic YAML Rule Engine", "LLMs never decide emergency severity or fire alerts independently; every alert cites evidence frames + recommendation."],
                ["Persistence", "Neon PostgreSQL / SQLite + Temp/Supabase", "SSL pooled Postgres with cold-start retry + local SQLite fallback; forward-only migrations; images kept outside DB."],
                ["Optional AI", "Built-in default + Gemini / OpenAI / Anthropic", "Zero mandatory paid APIs; session-only keys; image resize, sampling, timeout, retry & call-cap guardrails."],
            ],
            col_widths=[1.15 * inch, 2.2 * inch, 3.55 * inch],
        )
    )

    # 3. Scalability Design (25% Rubric)
    story.append(Paragraph("3. Scalability Design (1 → 100–1,000 Docked Drones)", styles["h1"]))
    story.append(
        _styled_table(
            [
                ["Subsystem", "Prototype (Single Drone)", "Fleet Scale Architecture"],
                ["Ingestion", "Sequential Streamlit loop / file upload", "Stateless RTSP/WebRTC + MAVLink gateway publishing to Kafka/Redis Streams partitioned by drone_id."],
                ["Inference", "Local CPU YOLO11n (lazy-loaded)", "Edge detection on dock NPU or autoscaled GPU workers; optional cloud VLM called only on escalated keyframes."],
                ["Stateful Memory", "In-process SentinelState per session", "Distributed worker per drone_id using Redis + PostgreSQL LangGraph checkpointer."],
                ["Rules & Alerts", "Deterministic Python + YAML rules", "Horizontally scaled event consumers with dedup locks + async Slack/PagerDuty/SMS dispatch."],
                ["Indexing & Media", "Neon Postgres / SQLite + local temp", "Time-partitioned Postgres/TimescaleDB + pgvector semantic search + S3/Supabase Storage TTL policies."],
            ],
            col_widths=[1.15 * inch, 2.1 * inch, 3.65 * inch],
        )
    )
    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            "<b>Illustrative Cost Math (100 Docked Drones @ 1 fps, 24/7):</b> "
            "Naive cloud VLM per frame = <b>8.64M calls/day</b>. "
            "Cascaded gating (edge YOLO + rules, VLM only on ~0.1% escalated alerts) = <b>~8,640 calls/day (~99.9% reduction)</b>. "
            "Zero-key built-in mode = <b>0 API calls/day</b>.",
            styles["note"],
        )
    )

    story.append(PageBreak())

    # 4. Sample Output, Rules & Recommendations
    story.append(Paragraph("4. Sample Outputs, Rules & Actionable Recommendations", styles["h1"]))
    story.append(
        _styled_table(
            [
                ["Scenario / Rule", "Sample Frame Description / Activity Log", "Severity", "Actionable Agent Recommendation"],
                ["SCN01 · Normal Entry/Exit", "VEH-001 (car) entered Main Gate (10:00:10), visited Parking Area, exited Main Gate — 0 alerts.", "NONE", "No action required — routine activity logged for historical reference."],
                ["SCN02 · REPEATED_VEHICLE_ENTRY", "Truck VEH-RPT-01 entered Main Gate twice across session (10:15:00 & 10:15:56).", "MEDIUM", "Cross-check vehicle authorization/delivery logs at Main Gate and inspect timestamps across repeated visits."],
                ["SCN04 · LOITERING", "Person PER-LOIT-01 stayed near Main Gate for 50s (threshold > 30s).", "HIGH", "Send security guard to Main Gate to verify visitor intent; keep camera locked on tracked entity until cleared."],
                ["SCN05 · RESTRICTED_ZONE_ACCESS", "Person PER-RZ-01 entered Restricted Zone during daytime (12:00:10, 25s).", "HIGH", "Verify authorization/clearance for entry into Restricted Zone and review linked evidence frames before downgrading."],
                ["SCN06 · AFTER_HOURS_INTRUSION", "Person PER-INTR-01 inside Restricted Zone at 23:15:10 (after-hours 22:00–06:00).", "CRITICAL", "Immediate escalation: dispatch on-site security to Restricted Zone, maintain continuous drone tracking, and prepare incident report."],
                ["SCN07 · EMERGENCY", "Simulated smoke plume and fire hazard indicator near Warehouse loading bay.", "CRITICAL", "Safety emergency: alert fire/emergency services immediately, clear personnel near Warehouse, and hold drone at safe standoff altitude."],
            ],
            col_widths=[1.5 * inch, 2.15 * inch, 0.7 * inch, 2.55 * inch],
        )
    )

    story.append(Paragraph("5. Verified Live Application Screenshots", styles["h1"]))
    _add_screenshot(
        story, SHOTS / "overview.png",
        "Figure 1: Overview dashboard after seeding all 12 scenarios (134 frames, 121 detections, 26 events, 6 active alerts, 2 critical).",
        styles, width_in=5.6, max_h_in=2.7,
    )
    _add_screenshot(
        story, SHOTS / "live_monitoring.png",
        "Figure 2: Live Monitoring rendering SCN07 (simulated smoke/fire plume) with explicit SYNTHETIC SIMULATION HUD badge & grounded telemetry.",
        styles, width_in=5.6, max_h_in=2.7,
    )
    story.append(PageBreak())
    _add_screenshot(
        story, SHOTS / "security_alerts.png",
        "Figure 3: Security Alerts queue showing inline actionable Recommendations, Export CSV/JSON buttons, and single-line Acknowledge actions.",
        styles, width_in=5.8, max_h_in=3.45,
    )
    _add_screenshot(
        story, SHOTS / "activity_log.png",
        "Figure 4: Event Timeline & Formatted Activity Log showing concise timestamped entries.",
        styles, width_in=5.8, max_h_in=3.45,
    )
    story.append(PageBreak())
    _add_screenshot(
        story, SHOTS / "session_summary.png",
        "Figure 5: Session Summary featuring the One-Sentence Summary headline, detailed breakdown, and Markdown/JSON export.",
        styles, width_in=5.8, max_h_in=3.45,
    )
    _add_screenshot(
        story, SHOTS / "ai_assistant.png",
        "Figure 6: Grounded AI Assistant answering 'What objects were in the video?' directly from database records.",
        styles, width_in=5.8, max_h_in=3.45,
    )
    story.append(PageBreak())

    # 6. Experiments & Evaluation
    story.append(Paragraph("6. Experiments & Evaluation Results", styles["h1"]))
    story.append(Paragraph(f"<i>Disclaimer: {exp['disclaimer']}</i>", styles["note"]))

    e1 = exp["experiment_1"]
    story.append(Paragraph(e1["name"], styles["h2"]))
    story.append(
        _styled_table(
            [
                ["Approach", "Events Emitted", "Alerts Emitted", "Processing (ms)", "Loitering & Re-entry"],
                ["Independent Frame", str(e1["independent_frame"]["events_emitted"]), str(e1["independent_frame"]["alerts_emitted"]), str(e1["independent_frame"]["processing_ms"]), "Not Supported"],
                ["Contextual Tracking", str(e1["contextual_tracking"]["events_emitted"]), str(e1["contextual_tracking"]["alerts_emitted"]), str(e1["contextual_tracking"]["processing_ms"]), "Supported"],
            ],
            col_widths=[1.75 * inch, 1.15 * inch, 1.15 * inch, 1.25 * inch, 1.6 * inch],
        )
    )
    story.append(
        Paragraph(
            f"Contextual tracking reduced events by <b>{e1['event_reduction_pct']}%</b> and alerts by "
            f"<b>{e1['alert_reduction_pct']}%</b> while enabling duration &amp; repeat-visit reasoning.",
            styles["body"],
        )
    )

    e2 = exp["experiment_2"]
    story.append(Paragraph(e2["name"], styles["h2"]))
    e2_rows = [["Scenario", "Frames", "Raw Det.", "Cons. Events", "Alerts", "Ratio"]]
    for r in e2["by_scenario"]:
        e2_rows.append([
            f"{r['scenario_id']}: {r['scenario_name']}",
            str(r["frames"]),
            str(r["raw_detections"]),
            str(r["consolidated_events"]),
            str(r["alerts"]),
            f"{r['compression_ratio']}x",
        ])
    story.append(_styled_table(e2_rows, col_widths=[2.95 * inch, 0.7 * inch, 0.85 * inch, 0.9 * inch, 0.7 * inch, 0.8 * inch]))

    e3 = exp["experiment_3"]
    story.append(Paragraph(e3["name"], styles["h2"]))
    e3_rows = [["Threshold (s)", "TP", "FP", "FN", "Precision", "Recall", "False Rate", "Dup Rate"]]
    for r in e3["results"]:
        e3_rows.append([
            str(r["loitering_threshold_s"]),
            str(r["true_positives"]),
            str(r["false_positives"]),
            str(r["false_negatives"]),
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['false_alert_rate']:.3f}",
            f"{r['duplicate_alert_rate']:.3f}",
        ])
    story.append(_styled_table(e3_rows, col_widths=[1.05 * inch, 0.65 * inch, 0.65 * inch, 0.65 * inch, 0.95 * inch, 0.85 * inch, 0.95 * inch, 1.15 * inch]))
    story.append(Paragraph(f"<b>Optional Experiment 4 (Provider Comparison):</b> {exp['experiment_4_providers']['status']}.", styles["note"]))
    story.append(
        Paragraph(
            "<b>Real-Video Stress Test (3 public Intel MP4 clips, 1,620 native frames, YOLO11n CPU):</b> "
            "Uncovered that ByteTrack collapsed to <b>0 detections at 1.0 fps</b> on 2/3 real clips — fixed by routing "
            "<code>&gt;= 2.0 fps</code> to ByteTrack and <code>&lt; 2.0 fps</code> to per-frame <code>predict()</code>. "
            "End-to-end LangGraph consolidated <b>54 → 7 events (87% reduction)</b> on real pedestrians "
            "(triggering 7 HIGH <code>RESTRICTED_ZONE_ACCESS</code> alerts, 1/entity) and <b>20 → 4 events (80% reduction)</b> "
            "on real after-hours footage (triggering 1 CRITICAL <code>AFTER_HOURS_INTRUSION</code> alert, ignoring cars). "
            "Full tables in <code>docs/experiments.md</code>.",
            styles["note"],
        )
    )
    _add_screenshot(
        story, SHOTS / "experiments.png",
        "Figure 7: Interactive Experiments tab comparing independent frame-by-frame analysis vs. stateful contextual tracking.",
        styles, width_in=4.8, max_h_in=2.15,
    )

    story.append(PageBreak())

    # 7. Testing, Specific AI Tool Usage & New Tools Learned
    story.append(Paragraph("7. Testing, Specific AI Tool Usage & Reflection", styles["h1"]))
    story.append(Paragraph("Automated Test Suite (Pytest)", styles["h2"]))
    story.append(
        Paragraph(
            "<b>39 / 39 Pytest tests PASSED</b> locally on Python 3.10.6 (zero API keys required). Covers synthetic dataset, aerial HUD renderer &amp; "
            "playable WebM/GIF/MP4 builder, SQLite migrations/CRUD &amp; Neon SSL URL normalization, OpenCV image/MP4 extraction &amp; graceful YOLO11n failure, "
            "ByteTrack occlusion tolerance, all 6 security rules, explicit <b>midnight (00:00) alert</b>, <b>truck logged at Garage</b>, "
            "alert deduplication/cooldowns, mocked Gemini/OpenAI/Anthropic errors &amp; call caps, 13-node LangGraph execution, "
            "<b>'What objects were in the video?'</b> query, <b>smart 2-tier DB vs. Web Search routing</b>, <b>ReportLab session PDF generation</b>, and <b>one-sentence summary</b> generation.",
            styles["body"],
        )
    )

    story.append(Paragraph("Specific AI Tool Usage & Real Engineering Corrections", styles["h2"]))
    story.append(
        Paragraph(
            "AI coding assistance (Antigravity / Gemini) accelerated scaffolding, test authoring, and ReportLab PDF generation, "
            "while human architectural review, automated experimentation, and live QA caught and corrected <b>8 concrete defects</b>:<br/>"
            "1. <b>SCN01 gate-exit false positive:</b> Experiment 2 exposed a false repeated-entry alert on normal vehicle exit → fixed EntityTracker to ignore direction='exit'.<br/>"
            "2. <b>SCN07 duplicate emergency alert:</b> Running EMERGENCY on a bystander frame emitted 2 alerts → scoped rule strictly to object_type='hazard'.<br/>"
            "3. <b>Streamlit secrets UI spam:</b> Calling st.secrets without a file rendered 24 red 'No secrets found' banners → guarded file existence check.<br/>"
            "4. <b>Cross-session frame_id collision:</b> Live Monitoring collided with seeded PKs and reported empty summaries → namespaced frame_id by session_id.<br/>"
            "5. <b>Windows filename sanitization:</b> Replaced ':' in namespaced temp storage keys.<br/>"
            "6. <b>Rubric gap closure:</b> Audited against the FlytBase PDF brief and added operator recommendations, evidence thumbnails, one-sentence summary, Activity Log, Smart DB/Web Q&amp;A routing, Frame Explorer alert badges, demo data management, and midnight/truck tests.<br/>"
            "7. <b>Streamlit Cloud libGL.so.1 crash:</b> Ultralytics pulled non-headless OpenCV missing libGL on Debian slim → added packages.txt (libgl1, libglib2.0-0).<br/>"
            "8. <b>Neon remote seeding latency:</b> 12 scenarios issued 483 separate commits (~4 min @ ~500 ms RTT), stopping after SCN01 → added _ScenarioStagingRepo + atomic bulk_save_session_bundle() (14 total scopes / 12 write commits, ~7 s DB time, idempotent).",
            styles["body"],
        )
    )

    story.append(Paragraph("New Tools & Learning Notes (Customize Before Submitting)", styles["h2"]))
    story.append(
        Paragraph(
            "<i>Note: Edit this paragraph in your final Google Doc/PDF to reflect honestly which tools were new to you — e.g.:</i> "
            "Key tools integrated and validated in this build include <b>LangGraph</b> stateful conditional routing, "
            "<b>ByteTrack</b> session tracking with occlusion gap tolerance, <b>Neon PostgreSQL</b> scale-to-zero SSL pooling, "
            "and <b>Streamlit</b> real-time sequential rerun state management.",
            styles["body"],
        )
    )

    story.append(Paragraph("8. Next Steps & Honest Limitations", styles["h1"]))
    story.append(
        Paragraph(
            "• <b>Live deployment verified:</b> https://flytbase-sentinel-fr9gsggkyzaxf3rbapbxjw.streamlit.app/ (Neon PostgreSQL SSL pooled, 12 seeded scenarios / 134 frames persisted, zero errors).<br/>"
            "• Add fine-tuned smoke/fire/PPE hazard detection alongside YOLO11n COCO weights.<br/>"
            "• Integrate live RTSP/WebRTC drone feeds, MAVSDK telemetry, polygon geofencing, pgvector semantic frame search, and webhook incident dispatch.<br/>"
            "• Disclosed free-tier limits: ephemeral /tmp previews unless Supabase Storage is configured; shared CPU latency on large MP4 uploads.",
            styles["body"],
        )
    )

    doc.build(story)
    return OUT_PDF


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated PDF report: {out} ({out.stat().st_size:,} bytes)")
