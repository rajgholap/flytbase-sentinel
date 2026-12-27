from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from agents.state import SentinelState
from config.settings import ExternalAIGuardrails, load_security_rules
from database.repository import SentinelRepository
from events.alert_manager import AlertManager
from events.event_manager import EventManager
from events.rule_engine import SecurityRuleEngine
from providers.base import BaseAIProvider
from providers.builtin import BuiltinPythonProvider
from simulation.telemetry import TelemetryPacket, validate_telemetry
from storage.base import BaseMediaStorage
from vision.tracker import EntityTracker


class SentinelRuntimeDeps:
    """Shared runtime dependencies injected into the 13-node LangGraph workflow."""

    def __init__(
        self,
        repository: SentinelRepository,
        storage: Optional[BaseMediaStorage] = None,
        provider: Optional[BaseAIProvider] = None,
        rule_engine: Optional[SecurityRuleEngine] = None,
        guardrails: Optional[ExternalAIGuardrails] = None,
        external_ai_enabled: bool = False,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.provider = provider or BuiltinPythonProvider()
        self.builtin_provider = BuiltinPythonProvider()
        self.rules_cfg = load_security_rules()
        self.rule_engine = rule_engine or SecurityRuleEngine(self.rules_cfg)
        self.guardrails = guardrails or ExternalAIGuardrails()
        self.external_ai_enabled = external_ai_enabled


def _to_dt(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val
    if isinstance(val, str):
        return datetime.fromisoformat(val)
    return datetime.utcnow()


def make_nodes(deps: SentinelRuntimeDeps) -> dict[str, Any]:
    """Build the 13 modular LangGraph node callables."""

    def ingest_input(state: SentinelState) -> SentinelState:
        raw = state.get("raw_input") or {}
        ts = _to_dt(raw.get("timestamp"))
        sid = state.get("session_id", "S")
        raw_fid = raw.get("frame_id", f"{sid}-F000")
        # Namespace synthetic/shared frame IDs by session_id to prevent cross-session PK collisions
        scoped_fid = raw_fid if raw_fid.startswith(f"{sid}:") or raw_fid.startswith(f"{sid}-") else f"{sid}:{raw_fid}"
        frame = {
            "frame_id": scoped_fid,
            "session_id": sid,
            "timestamp": ts,
            "location": raw.get("location"),
            "latitude": raw.get("latitude"),
            "longitude": raw.get("longitude"),
            "altitude": raw.get("altitude"),
            "description": raw.get("description", ""),
            "input_source": raw.get("input_source", state.get("input_mode", "synthetic")),
            "emergency_flag": bool(raw.get("emergency_flag", False)),
            "is_missing": bool(raw.get("is_missing", False)),
        }
        telemetry = {
            "frame_id": frame["frame_id"],
            "timestamp": ts,
            "latitude": raw.get("latitude"),
            "longitude": raw.get("longitude"),
            "altitude": raw.get("altitude"),
            "location": raw.get("location"),
            "battery_pct": raw.get("battery_pct", 90.0),
            "speed_mps": raw.get("speed_mps", 2.0),
            "heading_deg": raw.get("heading_deg", 0.0),
            "source": frame["input_source"],
        }
        return {
            "current_frame": frame,
            "current_telemetry": telemetry,
            "frame_missing": frame["is_missing"],
            "errors": list(state.get("errors") or []),
            "new_alerts": [],
            "rule_decisions": [],
            "updated_entities": [],
            "active_events_step": [],
            "resolved_events_step": [],
            "external_ai_used": False,
        }

    def validate_telemetry_node(state: SentinelState) -> SentinelState:
        mode = state.get("input_mode", "synthetic")
        tel = state.get("current_telemetry") or {}
        errors = list(state.get("errors") or [])

        # Uploaded media may omit GPS telemetry; treat zone as user-supplied or default
        if mode == "media" and tel.get("latitude") is None and tel.get("longitude") is None:
            return {
                "telemetry_valid": True,
                "telemetry_errors": [],
                "telemetry_warnings": [],
                "correlated_zone": tel.get("location") or "Uploaded Media",
            }

        pkt = TelemetryPacket(
            frame_id=tel.get("frame_id", "F"),
            timestamp=_to_dt(tel.get("timestamp")),
            latitude=tel.get("latitude"),
            longitude=tel.get("longitude"),
            altitude=tel.get("altitude"),
            location=tel.get("location"),
            battery_pct=tel.get("battery_pct"),
            speed_mps=tel.get("speed_mps"),
            heading_deg=tel.get("heading_deg"),
            source=tel.get("source", mode),
        )
        res = validate_telemetry(pkt, deps.rules_cfg)
        if not res.is_valid:
            errors.append(
                f"{pkt.frame_id}: Invalid telemetry ({'; '.join(res.errors)})"
            )
        return {
            "telemetry_valid": res.is_valid,
            "telemetry_errors": res.errors,
            "telemetry_warnings": res.warnings,
            "correlated_zone": res.resolved_zone or (tel.get("location") or "Unknown Zone"),
            "errors": errors,
        }

    def extract_frames(state: SentinelState) -> SentinelState:
        errors = list(state.get("errors") or [])
        frame = dict(state.get("current_frame") or {})
        if state.get("frame_missing"):
            errors.append(f"{frame.get('frame_id')}: Missing frame skipped (link drop).")
            return {"errors": errors, "visual_description": "Missing frame (signal dropped).", "description_provider": "builtin"}

        image_bytes = state.get("image_bytes")
        image_path = state.get("image_path")
        if image_bytes and deps.storage and not image_path:
            try:
                safe_fid = str(frame.get("frame_id", "frame")).replace(":", "_")
                obj_key = f"{state.get('session_id', 'session')}/{safe_fid}.jpg"
                image_path = deps.storage.save_bytes(obj_key, image_bytes)
            except Exception as exc:
                errors.append(f"Storage warning: {type(exc).__name__}: {exc}")
        frame["image_path"] = image_path
        return {"current_frame": frame, "image_path": image_path, "errors": errors}

    def detect_objects(state: SentinelState) -> SentinelState:
        raw = state.get("raw_input") or {}
        frame = state.get("current_frame") or {}
        fid = frame.get("frame_id", "F")
        incoming = raw.get("expected_objects") or raw.get("detections") or []
        detections: list[dict[str, Any]] = []
        for idx, obj in enumerate(incoming, start=1):
            if hasattr(obj, "model_dump"):
                obj = obj.model_dump()
            detections.append(
                {
                    "detection_id": obj.get("detection_id") or f"{fid}-D{idx:02d}",
                    "frame_id": fid,
                    "object_type": str(obj.get("object_type", "object")).lower(),
                    "tracking_id": obj.get("tracking_id"),
                    "confidence": float(obj.get("confidence", 0.0)),
                    "bounding_box": list(obj["bounding_box"]) if obj.get("bounding_box") else None,
                    "attributes": dict(obj.get("attributes") or {}),
                }
            )
        # Fallback description from built-in provider
        desc_resp = deps.builtin_provider.describe_frame(
            {
                "location": state.get("correlated_zone"),
                "detections": detections,
                "input_source": frame.get("input_source", "synthetic"),
                "description": frame.get("description", ""),
            }
        )
        return {
            "raw_detections": detections,
            "visual_description": desc_resp.text,
            "description_provider": "builtin",
            "external_ai_used": False,
        }

    def optional_visual_understanding(state: SentinelState) -> SentinelState:
        """Called ONLY when external AI is enabled, validated, and frame matches sampling interval."""
        errors = list(state.get("errors") or [])
        frame = state.get("current_frame") or {}
        resp = deps.provider.describe_frame(
            context={
                "location": state.get("correlated_zone"),
                "detections": state.get("raw_detections") or [],
                "input_source": frame.get("input_source", "synthetic"),
                "description": frame.get("description", ""),
            },
            image_bytes=state.get("image_bytes"),
        )
        if resp.success and resp.text:
            return {
                "visual_description": resp.text,
                "description_provider": f"{resp.provider}:{resp.model_name}",
                "external_ai_used": True,
            }
        if resp.error:
            errors.append(f"External AI ({deps.provider.provider_name}) fallback: {resp.error}")
        return {"errors": errors, "external_ai_used": False}

    def correlate_telemetry(state: SentinelState) -> SentinelState:
        frame = dict(state.get("current_frame") or {})
        zone = state.get("correlated_zone") or frame.get("location") or "Unknown Zone"
        frame["location"] = zone
        frame["description"] = state.get("visual_description") or frame.get("description", "")
        frame["description_provider"] = state.get("description_provider", "builtin")
        return {"current_frame": frame, "correlated_zone": zone}

    def update_entity_tracking(state: SentinelState) -> SentinelState:
        tracker = EntityTracker(max_gap_seconds=deps.rules_cfg.tracking.max_gap_seconds)
        if state.get("tracked_entities_snapshot"):
            tracker.restore(state["tracked_entities_snapshot"])
        frame = state.get("current_frame") or {}
        updated = tracker.update(
            detections=state.get("raw_detections") or [],
            frame_id=frame.get("frame_id", "F"),
            timestamp=_to_dt(frame.get("timestamp")),
            location=state.get("correlated_zone") or "Unknown Zone",
        )
        return {
            "updated_entities": [e.model_dump(mode="json") for e in updated],
            "tracked_entities_snapshot": tracker.snapshot(),
        }

    def detect_events(state: SentinelState) -> SentinelState:
        from vision.tracker import TrackedEntity

        ev_mgr = EventManager(exit_timeout_seconds=deps.rules_cfg.tracking.exit_timeout_seconds)
        if state.get("event_manager_snapshot"):
            ev_mgr.restore(state["event_manager_snapshot"])
        frame = state.get("current_frame") or {}
        entities = [TrackedEntity.model_validate(e) for e in (state.get("updated_entities") or [])]
        active, resolved = ev_mgr.update_from_entities(
            session_id=state.get("session_id", "S"),
            entities=entities,
            frame_id=frame.get("frame_id", "F"),
            timestamp=_to_dt(frame.get("timestamp")),
            location=state.get("correlated_zone") or "Unknown Zone",
            emergency_flag=bool(frame.get("emergency_flag", False)),
            frame_description=state.get("visual_description") or "",
        )
        if state.get("session_complete"):
            resolved.extend(ev_mgr.resolve_all())
        return {
            "active_events_step": [e.model_dump(mode="json") for e in active],
            "resolved_events_step": [e.model_dump(mode="json") for e in resolved],
            "event_manager_snapshot": ev_mgr.snapshot(),
        }

    def evaluate_security_rules(state: SentinelState) -> SentinelState:
        from events.event_manager import EventRecord

        frame = state.get("current_frame") or {}
        ts = _to_dt(frame.get("timestamp"))
        emg = bool(frame.get("emergency_flag", False))
        desc = state.get("visual_description") or ""

        decisions_out: list[dict[str, Any]] = []
        updated_active: list[dict[str, Any]] = []
        ev_mgr_snap = dict(state.get("event_manager_snapshot") or {})
        active_map = dict(ev_mgr_snap.get("active_events") or {})

        for raw_evt in state.get("active_events_step") or []:
            evt = EventRecord.model_validate(raw_evt)
            decs = deps.rule_engine.evaluate(
                evt, ts, emergency_flag=emg, frame_description=desc
            )
            key = f"{evt.tracking_id}::{evt.location}"
            dumped_evt = evt.model_dump(mode="json")
            updated_active.append(dumped_evt)
            if key in active_map:
                active_map[key] = dumped_evt
            for d in decs:
                decisions_out.append({"event": dumped_evt, "decision": d.model_dump(mode="json")})

        ev_mgr_snap["active_events"] = active_map
        return {
            "active_events_step": updated_active,
            "rule_decisions": decisions_out,
            "event_manager_snapshot": ev_mgr_snap,
        }

    def generate_alerts(state: SentinelState) -> SentinelState:
        from events.event_manager import EventRecord
        from events.rule_engine import RuleDecision

        alt_mgr = AlertManager()
        if state.get("alert_manager_snapshot"):
            alt_mgr.restore(state["alert_manager_snapshot"])
        frame = state.get("current_frame") or {}
        ts = _to_dt(frame.get("timestamp"))
        sid = state.get("session_id", "S")

        created_alerts: list[dict[str, Any]] = []
        for item in state.get("rule_decisions") or []:
            evt = EventRecord.model_validate(item["event"])
            dec = RuleDecision.model_validate(item["decision"])
            alerts = alt_mgr.process_decisions(sid, evt, [dec], ts)
            created_alerts.extend(a.model_dump(mode="json") for a in alerts)

        return {
            "new_alerts": created_alerts,
            "alert_manager_snapshot": alt_mgr.snapshot(),
        }

    def persist_observations(state: SentinelState) -> SentinelState:
        errors = list(state.get("errors") or [])
        frame = state.get("current_frame") or {}
        sid = state.get("session_id", "S")
        try:
            if frame.get("frame_id"):
                deps.repository.save_frame(
                    {
                        "frame_id": frame["frame_id"],
                        "session_id": sid,
                        "timestamp": _to_dt(frame.get("timestamp")),
                        "location": frame.get("location") or state.get("correlated_zone"),
                        "latitude": frame.get("latitude"),
                        "longitude": frame.get("longitude"),
                        "altitude": frame.get("altitude"),
                        "description": state.get("visual_description") or frame.get("description"),
                        "image_path": state.get("image_path") or frame.get("image_path"),
                        "input_source": frame.get("input_source", state.get("input_mode", "synthetic")),
                        "description_provider": state.get("description_provider", "builtin"),
                    }
                )
            if state.get("raw_detections") and state.get("telemetry_valid", True) and not state.get("frame_missing"):
                deps.repository.save_detections(state["raw_detections"])

            for evt in (state.get("active_events_step") or []) + (state.get("resolved_events_step") or []):
                deps.repository.upsert_event(
                    {
                        "event_id": evt["event_id"],
                        "session_id": sid,
                        "event_type": evt["event_type"],
                        "tracking_id": evt.get("tracking_id"),
                        "first_seen": _to_dt(evt["first_seen"]),
                        "last_seen": _to_dt(evt["last_seen"]),
                        "duration": evt.get("duration", 0.0),
                        "location": evt.get("location"),
                        "description": evt.get("description"),
                        "severity": evt.get("severity", "NONE"),
                        "evidence_frame_ids": evt.get("evidence_frame_ids") or [],
                        "status": evt.get("status", "DETECTED"),
                    }
                )
            for alt in state.get("new_alerts") or []:
                deps.repository.save_alert(
                    {
                        "alert_id": alt["alert_id"],
                        "event_id": alt["event_id"],
                        "severity": alt["severity"],
                        "rule_name": alt["rule_name"],
                        "alert_message": alt["alert_message"],
                        "timestamp": _to_dt(alt["timestamp"]),
                        "location": alt.get("location"),
                        "tracking_id": alt.get("tracking_id"),
                        "supporting_frame_ids": alt.get("supporting_frame_ids") or [],
                        "confidence": alt.get("confidence"),
                        "status": alt.get("status", "OPEN"),
                    }
                )
        except Exception as exc:
            errors.append(f"Persistence error: {type(exc).__name__}: {exc}")
        return {"errors": errors}

    def update_context(state: SentinelState) -> SentinelState:
        history = list(state.get("detection_history") or [])
        frame = state.get("current_frame") or {}
        if state.get("telemetry_valid", True) and not state.get("frame_missing"):
            history.append(
                {
                    "frame_id": frame.get("frame_id"),
                    "location": state.get("correlated_zone"),
                    "count": len(state.get("raw_detections") or []),
                }
            )
        # Keep bounded rolling history (last 50 entries)
        return {
            "detection_history": history[-50:],
            "processing_status": "COMPLETED" if state.get("session_complete") else "RUNNING",
        }

    def generate_session_summary(state: SentinelState) -> SentinelState:
        from assistant.summarizer import build_session_summary

        sid = state.get("session_id", "S")
        summary_text, _ = build_session_summary(
            repository=deps.repository,
            session_id=sid,
            provider=deps.provider if deps.external_ai_enabled and deps.provider.is_external else deps.builtin_provider,
        )
        deps.repository.upsert_session(
            session_id=sid,
            session_name=state.get("session_name", sid),
            input_mode=state.get("input_mode", "synthetic"),
            processing_status="COMPLETED",
            completed_at=datetime.utcnow(),
            summary=summary_text,
        )
        return {"session_summary": summary_text, "processing_status": "COMPLETED"}

    return {
        "ingest_input": ingest_input,
        "validate_telemetry": validate_telemetry_node,
        "extract_frames": extract_frames,
        "detect_objects": detect_objects,
        "optional_visual_understanding": optional_visual_understanding,
        "correlate_telemetry": correlate_telemetry,
        "update_entity_tracking": update_entity_tracking,
        "detect_events": detect_events,
        "evaluate_security_rules": evaluate_security_rules,
        "generate_alerts": generate_alerts,
        "persist_observations": persist_observations,
        "update_context": update_context,
        "generate_session_summary": generate_session_summary,
    }
