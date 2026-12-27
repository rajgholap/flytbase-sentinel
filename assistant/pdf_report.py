from __future__ import annotations

import io
from datetime import datetime
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from events.rule_engine import get_rule_recommendation

NAVY = colors.HexColor("#0B1020")
SLATE = colors.HexColor("#1E293B")
CYAN = colors.HexColor("#0284C7")
LIGHT = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")


def build_session_pdf_bytes(
    facts: dict[str, Any],
    one_sentence: str,
    detailed_summary: str,
    alerts: list[dict[str, Any]],
) -> bytes:
    """Generate a single-session executive incident/compliance PDF report in memory."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"FlytBase Sentinel Incident Report - {facts.get('session_id', 'ALL')}",
    )
    base = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=base["Title"], fontName="Helvetica-Bold", fontSize=18, textColor=NAVY, alignment=0, spaceAfter=4)
    sub_st = ParagraphStyle("S", parent=base["Normal"], fontName="Helvetica", fontSize=9.5, textColor=CYAN, spaceAfter=12)
    h_st = ParagraphStyle("H", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=NAVY, spaceBefore=10, spaceAfter=4)
    b_st = ParagraphStyle("B", parent=base["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.5, textColor=SLATE, spaceAfter=5)
    c_hdr = ParagraphStyle("CH", fontName="Helvetica-Bold", fontSize=7.5, textColor=colors.white)
    c_txt = ParagraphStyle("CT", fontName="Helvetica", fontSize=7.4, leading=9.6, textColor=SLATE)

    story = [
        Paragraph("FLYTBASE SENTINEL — INCIDENT &amp; COMPLIANCE REPORT", title_st),
        Paragraph(
            f"Session: {facts.get('session_name')} ({facts.get('session_id')}) · "
            f"Mode: {str(facts.get('input_mode', 'mixed')).upper()} · "
            f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
            sub_st,
        ),
        Paragraph("Executive One-Sentence Summary", h_st),
        Paragraph(one_sentence, b_st),
        Paragraph("Key Session Telemetry &amp; Counts", h_st),
    ]

    meta_tbl = Table(
        [
            [Paragraph("Metric", c_hdr), Paragraph("Value", c_hdr), Paragraph("Metric", c_hdr), Paragraph("Value", c_hdr)],
            [Paragraph("Total Frames", c_txt), Paragraph(str(facts.get("total_frames", 0)), c_txt),
             Paragraph("Raw Detections", c_txt), Paragraph(str(facts.get("total_detections", 0)), c_txt)],
            [Paragraph("Unique People", c_txt), Paragraph(str(facts.get("people_observed", 0)), c_txt),
             Paragraph("Unique Vehicles", c_txt), Paragraph(str(facts.get("vehicles_observed", 0)), c_txt)],
            [Paragraph("Consolidated Events", c_txt), Paragraph(str(facts.get("total_events", 0)), c_txt),
             Paragraph("Alerts (Critical)", c_txt), Paragraph(f"{facts.get('total_alerts', 0)} ({facts.get('critical_alerts', 0)})", c_txt)],
        ],
        colWidths=[1.6 * inch, 1.8 * inch, 1.6 * inch, 1.9 * inch],
    )
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Paragraph("Detailed Monitoring Summary", h_st))
    story.append(Paragraph(detailed_summary, b_st))

    story.append(Paragraph(f"Security Alerts &amp; Operator Recommendations ({len(alerts)})", h_st))
    if not alerts:
        story.append(Paragraph("No security alerts were raised during this session.", b_st))
    else:
        rows = [[
            Paragraph("Severity / Rule", c_hdr),
            Paragraph("Zone / Entity / Time", c_hdr),
            Paragraph("Reason &amp; Recommendation", c_hdr),
            Paragraph("Status", c_hdr),
        ]]
        for a in alerts[:25]:
            rec = get_rule_recommendation(a.get("rule_name", ""), a.get("location") or "property")
            ts_str = a["timestamp"].strftime("%H:%M:%S") if hasattr(a.get("timestamp"), "strftime") else str(a.get("timestamp"))
            rows.append([
                Paragraph(f"<b>{a.get('severity')}</b><br/>{a.get('rule_name')}", c_txt),
                Paragraph(f"{a.get('location')}<br/>{a.get('tracking_id')} @ {ts_str}", c_txt),
                Paragraph(f"{a.get('alert_message')}<br/><i>Rec: {rec}</i>", c_txt),
                Paragraph(str(a.get("status", "OPEN")), c_txt),
            ])
        al_tbl = Table(rows, colWidths=[1.35 * inch, 1.35 * inch, 3.45 * inch, 0.75 * inch], repeatRows=1)
        al_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(al_tbl)

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "<i>Disclaimer: Generated automatically by FlytBase Sentinel prototype. "
            "Verify provenance mode (SYNTHETIC vs. MEDIA) before operational use. "
            "Security rules execute deterministically without LLM alert authority.</i>",
            ParagraphStyle("Disc", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.8, textColor=colors.HexColor("#64748B")),
        )
    )
    doc.build(story)
    return buf.getvalue()
