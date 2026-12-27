from __future__ import annotations

from typing import Any, Optional

from database.repository import SentinelRepository
from providers.base import BaseAIProvider
from providers.builtin import BuiltinPythonProvider
from vision.tracker import VEHICLE_TYPES


def collect_session_facts(
    repository: SentinelRepository,
    session_id: Optional[str] = None,
) -> dict[str, Any]:
    session = repository.get_session(session_id) if session_id else None
    frames = repository.search_frames(session_id=session_id, limit=1000)
    detections = repository.get_detections(session_id=session_id)
    events = repository.list_events(session_id=session_id, limit=1000)
    alerts = repository.list_alerts(session_id=session_id, limit=1000)

    # Namespace ByteTrack IDs by session when aggregating across ALL sessions
    people_pairs = sorted(
        {
            (d["session_id"], d["tracking_id"])
            for d in detections
            if d["object_type"] == "person" and d.get("tracking_id")
        }
    )
    vehicle_pairs = sorted(
        {
            (d["session_id"], d["tracking_id"])
            for d in detections
            if d["object_type"] in VEHICLE_TYPES and d.get("tracking_id")
        }
    )
    people_ids = [tid if session_id else f"{tid}" for _, tid in people_pairs]
    vehicle_ids = [tid if session_id else f"{tid}" for _, tid in vehicle_pairs]
    locations = sorted({f["location"] for f in frames if f.get("location")})
    critical_alerts = [a for a in alerts if a["severity"] == "CRITICAL"]
    high_alerts = [a for a in alerts if a["severity"] == "HIGH"]

    return {
        "session_id": session_id or "ALL",
        "session_name": session["session_name"] if session else "All Recorded Sessions",
        "input_mode": session["input_mode"] if session else "mixed",
        "total_frames": len(frames),
        "total_detections": len(detections),
        "people_observed": len(people_ids),
        "people_ids": people_ids,
        "vehicles_observed": len(vehicle_ids),
        "vehicle_ids": vehicle_ids,
        "total_events": len(events),
        "important_events": [
            {
                "event_id": e["event_id"],
                "event_type": e["event_type"],
                "tracking_id": e["tracking_id"],
                "location": e["location"],
                "duration": e["duration"],
                "severity": e["severity"],
                "status": e["status"],
            }
            for e in events
            if e.get("severity") not in (None, "NONE")
        ][:15],
        "total_alerts": len(alerts),
        "critical_alerts": len(critical_alerts),
        "high_alerts": len(high_alerts),
        "locations": locations,
        "alert_rules": sorted({a["rule_name"] for a in alerts}),
        "critical_rules": sorted({a["rule_name"] for a in critical_alerts}),
    }


def build_one_sentence_summary(facts: dict[str, Any]) -> str:
    """Crisp single-sentence headline summary (assignment brownie-point requirement)."""
    if facts.get("total_frames", 0) == 0:
        return "No monitoring frames have been processed yet."
    locs = ", ".join(facts.get("locations", [])[:3]) or "monitored zones"
    if len(facts.get("locations", [])) > 3:
        locs += f" (+{len(facts['locations']) - 3} more)"
    if facts.get("total_alerts", 0) == 0:
        return (
            f"Across {facts['total_frames']} frame(s) covering {locs}, "
            f"{facts['people_observed']} person(s) and {facts['vehicles_observed']} vehicle(s) "
            f"were observed with no security alerts raised."
        )
    crit_rules = ", ".join(facts.get("critical_rules", []))
    crit_detail = (
        f"{facts['critical_alerts']} critical: {crit_rules}"
        if crit_rules
        else f"{facts['critical_alerts']} critical"
    )
    return (
        f"Across {facts['total_frames']} frame(s) covering {locs}, "
        f"{facts['people_observed']} person(s) and {facts['vehicles_observed']} vehicle(s) "
        f"triggered {facts['total_alerts']} alert(s) ({crit_detail})."
    )


def build_session_summary(
    repository: SentinelRepository,
    session_id: Optional[str] = None,
    provider: Optional[BaseAIProvider] = None,
) -> tuple[str, dict[str, Any]]:
    facts = collect_session_facts(repository, session_id=session_id)
    active_provider = provider or BuiltinPythonProvider()

    if facts["total_frames"] == 0:
        return (
            "No frames have been recorded for this session yet. Run a synthetic scenario "
            "or process uploaded media in Live Monitoring first.",
            facts,
        )

    resp = active_provider.summarize_session(facts)
    if resp.success and resp.text:
        return resp.text, facts

    fallback = BuiltinPythonProvider().summarize_session(facts)
    return fallback.text, facts
