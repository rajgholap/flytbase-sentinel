from __future__ import annotations

import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from assistant.summarizer import build_session_summary
from database.repository import SentinelRepository
from providers.base import BaseAIProvider
from providers.builtin import BuiltinPythonProvider
from vision.tracker import VEHICLE_TYPES

ZONE_ALIASES: dict[str, str] = {
    "main gate": "Main Gate",
    "gate": "Main Gate",
    "parking area": "Parking Area",
    "parking": "Parking Area",
    "garage": "Garage",
    "warehouse": "Warehouse",
    "restricted zone": "Restricted Zone",
    "restricted": "Restricted Zone",
    "residential building": "Residential Building",
    "residential": "Residential Building",
}

OBJECT_ALIASES: dict[str, str] = {
    "person": "person",
    "people": "person",
    "pedestrian": "person",
    "anyone": "person",
    "someone": "person",
    "human": "person",
    "car": "car",
    "cars": "car",
    "sedan": "car",
    "truck": "truck",
    "trucks": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "bike": "motorcycle",
    "bicycle": "bicycle",
}


class AssistantAnswer(BaseModel):
    question: str
    answer: str
    intent: str
    route: str = "database"  # "database" | "web_search"
    evidence_count: int = 0
    evidence_records: list[dict[str, Any]] = Field(default_factory=list)
    web_sources: list[dict[str, str]] = Field(default_factory=list)
    provider_used: str = "builtin"
    external_ai_used: bool = False
    warning: Optional[str] = None


def should_route_to_web(question: str) -> bool:
    """Route external knowledge/regulation/definition questions to Web Search.

    Any question mentioning property records, tracked IDs, sessions, alerts,
    or site activity is strictly kept on the DATABASE route.
    """
    q = (question or "").lower().strip()
    if not q:
        return False

    # Never route explicit tracked entity IDs or session/property-activity queries to the web
    if re.search(r"\b(?:veh|per|haz|bt|trk)-[a-z0-9-]+\b", q):
        return False

    strict_session_markers = (
        "this video", "the video", "this session", "the session",
        "this property", "our property", "today", "tonight",
        "happened", "logged", "detected", "entered", "observed",
        "tracked", "spotted", "alert", "alerts", "frame", "frames",
        "summarize", "summarise", "summary", "how many", "which objects",
        "what objects", "in the warehouse", "at the warehouse", "at warehouse",
        "in the garage", "at the garage", "at garage",
        "in the parking", "at the parking", "at parking",
        "at the main gate", "near the main gate", "at main gate",
        "in the restricted", "enter the restricted", "entered the restricted",
        "after midnight", "after hours", "after-hours",
    )
    if any(m in q for m in strict_session_markers):
        return False

    # Explicit definition / general concept questions route to Web Search
    # even if they share a word with a zone or object (e.g. "What's warehouse?")
    definition_prefixes = (
        "what's ", "whats ", "what is ", "what are ",
        "define ", "meaning of ", "who is ", "who invented ",
        "difference between ", "explain ",
    )
    if q.startswith(definition_prefixes):
        return True

    db_markers = (
        "restricted zone", "main gate", "parking area", "garage", "warehouse",
        "residential building", "loiter", "intrusion", "truck event",
    )
    if any(m in q for m in db_markers):
        return False

    web_markers = (
        "how does ", "faa", "dgca", "part 107", "regulation", "regulations",
        "rule for", "law for", "legal ", "sop", "best practice", "best practices",
        "standard protocol", "weather", "news", "latest", "guideline",
        "guidelines", "altitude limit", "drone law", "bytetrack", "yolo",
        "langgraph", "flytbase", "neon", "streamlit", "supabase",
    )
    return any(m in q for m in web_markers)


def _is_after_midnight(ts: Any) -> bool:
    try:
        return ts.hour >= 22 or ts.hour < 6
    except Exception:
        return False


def answer_question(
    repository: SentinelRepository,
    question: str,
    session_id: Optional[str] = None,
    provider: Optional[BaseAIProvider] = None,
    external_ai_enabled: bool = False,
    web_search_enabled: bool = True,
) -> AssistantAnswer:
    """Smart 2-tier router: strict DATABASE grounding for property events + optional WEB SEARCH for external knowledge."""
    q_raw = (question or "").strip()
    q = q_raw.lower()

    if not q:
        return AssistantAnswer(
            question=q_raw,
            answer="Please enter a security investigation question.",
            intent="empty",
        )

    # Smart Route: External knowledge / regulations / definitions -> WEB SEARCH
    if web_search_enabled and should_route_to_web(q_raw):
        return _answer_via_web(q_raw, provider, external_ai_enabled)

    # 0. Greeting / help intent (normal conversational inputs)
    if re.fullmatch(r"(hi|hello|hey|help|what can you do\??|who are you\??|status)[!.?]*", q):
        metrics = repository.get_overview_metrics(session_id=session_id)
        return AssistantAnswer(
            question=q_raw,
            answer=(
                f"Hello! I'm the FlytBase Sentinel database-grounded assistant "
                f"(currently indexing **{metrics['total_frames']} frame(s)**, "
                f"**{metrics['total_events']} event(s)**, and **{metrics['active_alerts']} open alert(s)**). "
                "Because built-in mode is deterministic (no LLM required), try asking about:\n"
                "- **Objects:** *'What objects were in the video?'*, *'How many people?'*, *'Show car events'*\n"
                "- **Zones:** *'What happened at Warehouse?'*, *'Activity in Garage?'*, *'Restricted zone entries?'*\n"
                "- **Entities:** *'Where did VEH-001 go?'*, *'Track PER-LOIT-01'*\n"
                "- **Alerts & Hazards:** *'Any smoke or fire?'*, *'Show open alerts'*, *'Show critical alerts'*\n"
                "- **Summaries:** *'Summarize this monitoring session.'*\n"
                "*(Tip: Enable Gemini, OpenAI, or Anthropic in **Settings** for natural-language phrasing over retrieved DB evidence.)*"
            ),
            intent="help_greeting",
            evidence_count=metrics["total_events"],
            provider_used="builtin",
            external_ai_used=False,
        )

    # 0b. Specific entity / tracking ID lookup (e.g. VEH-001, PER-LOIT-01, BT-2)
    tid_match = re.search(r"\b((?:VEH|PER|HAZ|BT|TRK)-[A-Z0-9-]+)\b", q_raw.upper())
    if tid_match:
        tid = tid_match.group(1)
        events = repository.list_events(session_id=session_id, tracking_id=tid)
        if not events:
            evidence_text = f"No events were found for tracking ID `{tid}` in the selected scope."
        else:
            lines = [
                f"- {e['event_id']}: {e['event_type']} at {e['location']} "
                f"({e['first_seen'].strftime('%H:%M:%S')} → {e['last_seen'].strftime('%H:%M:%S')}, "
                f"{e['duration']:.0f}s, severity: {e['severity']})"
                for e in events
            ]
            evidence_text = f"Found {len(events)} event(s) for `{tid}`:\n" + "\n".join(lines)
        return _finalize(q_raw, "entity_lookup", evidence_text, events, provider, external_ai_enabled)

    # 1. Session summary intent
    if any(k in q for k in ("summarise", "summarize", "summary", "overview of this session")):
        active_prov = (
            provider
            if (external_ai_enabled and provider and provider.is_external)
            else BuiltinPythonProvider()
        )
        summary_text, facts = build_session_summary(
            repository, session_id=session_id, provider=active_prov
        )
        return AssistantAnswer(
            question=q_raw,
            answer=summary_text,
            intent="session_summary",
            evidence_count=facts["total_events"],
            evidence_records=facts.get("important_events", []),
            provider_used=active_prov.provider_name if external_ai_enabled else "builtin",
            external_ai_used=bool(external_ai_enabled and active_prov.is_external),
        )

    # 1b. "What objects were in the video?" / object inventory intent
    if any(k in q for k in ("what objects", "which objects", "objects were", "objects detected", "list objects", "what was in")):
        dets = repository.get_detections(session_id=session_id)
        if not dets:
            evidence_text = "No objects were detected or recorded in the database for the selected scope."
        else:
            counts: dict[str, set[str]] = {}
            for d in dets:
                otype = str(d.get("object_type", "object"))
                tid = str(d.get("tracking_id") or d.get("detection_id"))
                counts.setdefault(otype, set()).add(tid)
            parts = []
            for otype, tids in sorted(counts.items()):
                sorted_ids = sorted(tids)
                shown = ", ".join(sorted_ids[:5])
                extra = f" (+{len(sorted_ids) - 5} more)" if len(sorted_ids) > 5 else ""
                parts.append(f"{otype} ({len(sorted_ids)} unique: {shown}{extra})")
            evidence_text = (
                f"Detected {len(dets)} raw observation(s) across {len(counts)} object class(es): "
                + "; ".join(parts) + "."
            )
        return _finalize(q_raw, "object_inventory", evidence_text, dets[:20], provider, external_ai_enabled)

    # 2. Smoke / Fire / Emergency / Critical alerts intent
    if any(k in q for k in ("smoke", "fire", "hazard", "emergency")):
        alerts = repository.list_alerts(session_id=session_id, rule_name="EMERGENCY")
        events = repository.list_events(session_id=session_id, event_type="EMERGENCY")
        if not alerts and not events:
            evidence_text = "No smoke, fire, or emergency events were recorded in the selected scope."
        else:
            lines = [
                f"- [{a['alert_id']}] {a['location']} ({a['timestamp'].strftime('%H:%M:%S')}) — {a['alert_message']}"
                for a in alerts
            ]
            evidence_text = (
                f"Yes — found {len(events)} emergency event(s) and {len(alerts)} EMERGENCY alert(s):\n"
                + "\n".join(lines)
            )
        return _finalize(q_raw, "emergency_lookup", evidence_text, alerts or events, provider, external_ai_enabled)

    if "critical" in q:
        alerts = repository.list_alerts(session_id=session_id, severity="CRITICAL")
        if not alerts:
            evidence_text = "No CRITICAL alerts were found in the database for the selected scope."
        else:
            lines = [
                f"- [{a['alert_id']}] {a['rule_name']} at {a['location']} ({a['tracking_id']}) — {a['alert_message']}"
                for a in alerts
            ]
            evidence_text = f"Found {len(alerts)} CRITICAL alert(s):\n" + "\n".join(lines)
        return _finalize(q_raw, "critical_alerts", evidence_text, alerts, provider, external_ai_enabled)

    # 2b. Alert status / severity queries ("show open alerts", "high alerts", "all alerts")
    if "alert" in q:
        sev_filter = None
        for s_lbl in ("HIGH", "MEDIUM", "LOW"):
            if s_lbl.lower() in q:
                sev_filter = s_lbl
                break
        st_filter = None
        if "unacknowledged" in q or "open" in q or "active" in q:
            st_filter = "OPEN"
        elif "acknowledged" in q or "acked" in q:
            st_filter = "ACKNOWLEDGED"
        alerts = repository.list_alerts(session_id=session_id, severity=sev_filter, status=st_filter)
        if not alerts:
            evidence_text = "No alerts match that filter in the database for the selected scope."
        else:
            lines = [
                f"- [{a['alert_id']}] {a['severity']} | {a['rule_name']} at {a['location']} ({a['tracking_id']}) — status: {a['status']}"
                for a in alerts[:15]
            ]
            evidence_text = f"Found {len(alerts)} matching alert(s):\n" + "\n".join(lines)
        return _finalize(q_raw, "alerts_lookup", evidence_text, alerts, provider, external_ai_enabled)

    # 3. Truck events intent
    if "truck" in q:
        dets = [d for d in repository.get_detections(session_id=session_id) if d["object_type"] == "truck"]
        truck_ids = sorted({d["tracking_id"] for d in dets if d.get("tracking_id")})
        events = [e for e in repository.list_events(session_id=session_id) if e.get("tracking_id") in truck_ids]
        if not events:
            evidence_text = "No truck events were found in the database for the selected scope."
        else:
            lines = [
                f"- {e['event_id']}: {e['event_type']} ({e['tracking_id']}) at {e['location']} "
                f"for {e['duration']:.0f}s [severity: {e['severity']}]"
                for e in events
            ]
            evidence_text = f"Found {len(events)} truck event(s) across {len(truck_ids)} truck ID(s):\n" + "\n".join(lines)
        return _finalize(q_raw, "truck_events", evidence_text, events, provider, external_ai_enabled)

    # 4. After-midnight / after-hours suspicious activity
    if any(k in q for k in ("after midnight", "after-hours", "after hours", "night", "suspicious")):
        events = [
            e
            for e in repository.list_events(session_id=session_id)
            if _is_after_midnight(e["first_seen"]) or e["severity"] in ("HIGH", "CRITICAL")
        ]
        alerts = repository.list_alerts(session_id=session_id)
        night_alerts = [a for a in alerts if _is_after_midnight(a["timestamp"]) or a["severity"] == "CRITICAL"]
        if not events and not night_alerts:
            evidence_text = "No after-hours or high-severity suspicious activity was found in the database."
        else:
            lines = [
                f"- {e['event_id']}: {e['event_type']} ({e['tracking_id']}) at {e['location']} "
                f"at {e['first_seen'].strftime('%H:%M:%S')} [severity: {e['severity']}]"
                for e in events[:15]
            ]
            evidence_text = (
                f"Found {len(events)} after-hours/high-severity event(s) and {len(night_alerts)} matching alert(s):\n"
                + "\n".join(lines)
            )
        return _finalize(q_raw, "after_hours_activity", evidence_text, events, provider, external_ai_enabled)

    # 5. Restricted zone inquiry
    if "restricted" in q:
        events = repository.list_events(session_id=session_id, location="Restricted Zone")
        if not events:
            evidence_text = "No entries into the Restricted Zone are recorded in the database."
        else:
            lines = [
                f"- {e['event_id']}: {e['tracking_id']} ({e['event_type']}) at "
                f"{e['first_seen'].strftime('%H:%M:%S')} for {e['duration']:.0f}s [severity: {e['severity']}]"
                for e in events
            ]
            evidence_text = f"Yes — {len(events)} Restricted Zone event(s) recorded:\n" + "\n".join(lines)
        return _finalize(q_raw, "restricted_zone", evidence_text, events, provider, external_ai_enabled)

    # 6. Loitering duration near main gate
    if any(k in q for k in ("how long", "loiter", "main gate", "stay")):
        events = repository.list_events(session_id=session_id, location="Main Gate")
        person_or_loit = [
            e for e in events if e["event_type"] == "LOITERING" or (e.get("tracking_id") or "").startswith("PER-")
        ]
        target = person_or_loit or events
        if not target:
            evidence_text = "No person/loitering events near Main Gate were found in the database."
        else:
            longest = max(target, key=lambda e: float(e.get("duration") or 0.0))
            lines = [
                f"- {e['tracking_id']} ({e['event_type']}): stayed {e['duration']:.0f}s "
                f"(frames: {len(e['evidence_frame_ids'])}, severity: {e['severity']})"
                for e in target
            ]
            evidence_text = (
                f"Longest recorded duration near Main Gate: {longest['tracking_id']} stayed "
                f"{longest['duration']:.0f}s.\n" + "\n".join(lines)
            )
        return _finalize(q_raw, "loitering_duration", evidence_text, target, provider, external_ai_enabled)

    # 7. Vehicle entry count
    if "vehicle" in q or "entered" in q:
        dets = [d for d in repository.get_detections(session_id=session_id) if d["object_type"] in VEHICLE_TYPES]
        unique_vehicles = sorted({d["tracking_id"] for d in dets if d.get("tracking_id")})
        gate_events = [
            e for e in repository.list_events(session_id=session_id)
            if e["event_type"] in ("VEHICLE_ENTRY", "REPEATED_VEHICLE_ENTRY")
        ]
        if not unique_vehicles:
            evidence_text = "0 vehicles were recorded in the database for the selected scope."
        else:
            evidence_text = (
                f"{len(unique_vehicles)} unique vehicle(s) were observed "
                f"({', '.join(unique_vehicles)}), producing {len(gate_events)} Main Gate entry event(s)."
            )
        return _finalize(q_raw, "vehicle_count", evidence_text, gate_events, provider, external_ai_enabled)

    # 7b. Specific object class lookup (cars, people, motorcycles, bicycles, buses)
    matched_obj = next(
        (canon for alias, canon in OBJECT_ALIASES.items() if re.search(rf"\b{re.escape(alias)}\b", q)),
        None,
    )
    if matched_obj:
        dets = [d for d in repository.get_detections(session_id=session_id) if d["object_type"] == matched_obj]
        ids = sorted({d["tracking_id"] for d in dets if d.get("tracking_id")})
        events = [e for e in repository.list_events(session_id=session_id) if e.get("tracking_id") in ids]
        if not ids:
            evidence_text = f"No `{matched_obj}` detections were recorded in the selected scope."
        else:
            shown = ", ".join(ids[:6])
            extra = f" (+{len(ids) - 6} more)" if len(ids) > 6 else ""
            evidence_text = (
                f"Found **{len(ids)} unique `{matched_obj}`** entity/entities ({shown}{extra}) "
                f"across **{len(dets)}** frame detection(s) and **{len(events)}** consolidated event(s)."
            )
        return _finalize(q_raw, "object_class_lookup", evidence_text, events or dets[:10], provider, external_ai_enabled)

    # 7c. Specific property zone lookup (Warehouse, Garage, Parking Area, Residential Building, etc.)
    matched_zone = next(
        (canon for alias, canon in ZONE_ALIASES.items() if alias in q),
        None,
    )
    if matched_zone:
        events = repository.list_events(session_id=session_id, location=matched_zone)
        if not events:
            evidence_text = f"No events were recorded at **{matched_zone}** in the selected scope."
        else:
            lines = [
                f"- {e['event_id']}: {e['event_type']} ({e['tracking_id']}) at "
                f"{e['first_seen'].strftime('%H:%M:%S')} for {e['duration']:.0f}s [severity: {e['severity']}]"
                for e in events[:12]
            ]
            evidence_text = f"Found {len(events)} event(s) at **{matched_zone}**:\n" + "\n".join(lines)
        return _finalize(q_raw, "zone_lookup", evidence_text, events, provider, external_ai_enabled)

    # 7d. Count / overview metrics questions ("how many frames/events")
    if any(k in q for k in ("how many", "count", "total", "stats", "metrics")):
        m = repository.get_overview_metrics(session_id=session_id)
        evidence_text = (
            f"Current database totals: **{m['total_frames']} frame(s)**, "
            f"**{m['total_detections']} raw detection(s)**, "
            f"**{m['total_events']} consolidated event(s)**, "
            f"**{m['active_alerts']} open alert(s)**, and "
            f"**{m['critical_alerts']} critical alert(s)**."
        )
        return _finalize(q_raw, "metrics_lookup", evidence_text, [m], provider, external_ai_enabled)

    # 8. Honest grounded fallback (if web search is enabled, try it for non-DB questions; never fabricate)
    if web_search_enabled:
        return _answer_via_web(q_raw, provider, external_ai_enabled, fallback_from_db=True)

    alerts = repository.list_alerts(session_id=session_id, limit=10)
    events = repository.list_events(session_id=session_id, limit=10)
    if not alerts and not events:
        evidence_text = (
            "No records exist in the database for the current scope. "
            "Load demo data or run a scenario in Live Monitoring first, then ask your question again."
        )
    else:
        evidence_text = (
            f"I couldn't match a specific database filter for *\"{q_raw}\"* in offline built-in mode "
            f"(which has no LLM and never fabricates answers). Database currently holds "
            f"{len(events)} recent event(s) and {len(alerts)} alert(s).\n\n"
            "Try asking about a **zone** (*Warehouse, Garage, Parking Area, Main Gate, Restricted Zone*), "
            "an **object** (*person, car, truck, motorcycle*), a **tracking ID** (*VEH-001, PER-LOIT-01*), "
            "or **hazards/alerts** (*fire, smoke, open alerts, critical alerts*). "
            "Enable **Smart Web Search Routing** for external/general questions, or enable Gemini/OpenAI/Anthropic in **Settings**."
        )
    return _finalize(q_raw, "general_lookup", evidence_text, alerts or events, provider, external_ai_enabled)


def _answer_via_web(
    question: str,
    provider: Optional[BaseAIProvider],
    external_ai_enabled: bool,
    fallback_from_db: bool = False,
) -> AssistantAnswer:
    from assistant.web_search import search_web_ddg

    ws = search_web_ddg(question, max_results=4)
    if not ws.success or not ws.results:
        err_clean = (ws.error or "no results returned").rstrip(".")
        return AssistantAnswer(
            question=question,
            answer=(
                f"This question was routed to **Web Search** (external reference, not stored in the property database), "
                f"but search was unavailable: {err_clean}."
            ),
            intent="web_search_fallback" if fallback_from_db else "web_search",
            route="web_search",
            provider_used="web_search (unavailable)",
            warning=ws.error,
        )

    sources = [r.model_dump() for r in ws.results]
    evidence_lines = [
        f"- **{r.title}**: {r.snippet} ([source]({r.url}))"
        for r in ws.results
    ]
    base_answer = (
        "External web reference results *(not property database records — never used for security alerts)*:\n\n"
        + "\n".join(evidence_lines)
    )

    if external_ai_enabled and provider and provider.is_external:
        raw_ctx = "\n".join(f"{r.title} ({r.url}): {r.snippet}" for r in ws.results)
        resp = provider.answer_grounded_question(question, raw_ctx)
        if resp.success and resp.text:
            return AssistantAnswer(
                question=question,
                answer=resp.text,
                intent="web_search_synthesized",
                route="web_search",
                evidence_count=len(sources),
                web_sources=sources,
                provider_used=f"web_search + {resp.provider}:{resp.model_name}",
                external_ai_used=True,
            )

    return AssistantAnswer(
        question=question,
        answer=base_answer,
        intent="web_search_fallback" if fallback_from_db else "web_search",
        route="web_search",
        evidence_count=len(sources),
        web_sources=sources,
        provider_used="web_search (duckduckgo)",
        external_ai_used=False,
    )


def _finalize(
    question: str,
    intent: str,
    evidence_text: str,
    records: list[dict[str, Any]],
    provider: Optional[BaseAIProvider],
    external_ai_enabled: bool,
) -> AssistantAnswer:
    if external_ai_enabled and provider and provider.is_external:
        resp = provider.answer_grounded_question(question, evidence_text)
        if resp.success and resp.text:
            return AssistantAnswer(
                question=question,
                answer=resp.text,
                intent=intent,
                evidence_count=len(records),
                evidence_records=records[:20],
                provider_used=f"{resp.provider}:{resp.model_name}",
                external_ai_used=True,
            )
        return AssistantAnswer(
            question=question,
            answer=evidence_text,
            intent=intent,
            evidence_count=len(records),
            evidence_records=records[:20],
            provider_used="builtin (fallback)",
            external_ai_used=False,
            warning=resp.error,
        )

    return AssistantAnswer(
        question=question,
        answer=evidence_text,
        intent=intent,
        evidence_count=len(records),
        evidence_records=records[:20],
        provider_used="builtin",
        external_ai_used=False,
    )
