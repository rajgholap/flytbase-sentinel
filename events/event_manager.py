from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from vision.tracker import VEHICLE_TYPES, TrackedEntity

EventStatus = Literal["DETECTED", "TRACKING", "CONFIRMED", "RESOLVED"]
SeverityLevel = Literal["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


class EventRecord(BaseModel):
    event_id: str
    session_id: str
    event_type: str
    tracking_id: str
    object_type: str = "object"
    first_seen: datetime
    last_seen: datetime
    duration: float = 0.0
    location: str
    description: str
    severity: SeverityLevel = "NONE"
    evidence_frame_ids: list[str] = Field(default_factory=list)
    status: EventStatus = "DETECTED"
    entry_count: int = 1
    confidence: float = 0.9


class EventManager:
    """Consolidates cross-frame entity observations into stateful lifecycle events."""

    def __init__(self, exit_timeout_seconds: float = 15.0) -> None:
        self.exit_timeout_seconds = exit_timeout_seconds
        self.active_events: dict[str, EventRecord] = {}
        self.completed_events: list[EventRecord] = []
        self._event_seq = 0

    def _next_event_id(self, session_id: str) -> str:
        self._event_seq += 1
        return f"{session_id}-EVT-{self._event_seq:03d}"

    def _active_key(self, tracking_id: str, location: str) -> str:
        return f"{tracking_id}::{location}"

    def _base_event_type(self, object_type: str, location: str) -> str:
        loc = location.lower()
        if object_type == "person":
            if "restricted" in loc:
                return "RESTRICTED_ZONE_ACCESS"
            if "gate" in loc:
                return "PERSON_ENTRY"
            return "PEDESTRIAN_MOVEMENT"
        if object_type in VEHICLE_TYPES:
            if "gate" in loc:
                return "VEHICLE_ENTRY"
            return "VEHICLE_ACTIVITY"
        return "OBJECT_ACTIVITY"

    def update_from_entities(
        self,
        session_id: str,
        entities: list[TrackedEntity],
        frame_id: str,
        timestamp: datetime,
        location: str,
        emergency_flag: bool = False,
        frame_description: str = "",
    ) -> tuple[list[EventRecord], list[EventRecord]]:
        """Update active events and resolve expired ones. Returns (updated_active, newly_resolved)."""
        updated_active: list[EventRecord] = []
        newly_resolved: list[EventRecord] = []
        touched_keys: set[str] = set()

        for ent in entities:
            key = self._active_key(ent.tracking_id, ent.last_location)
            touched_keys.add(key)
            entry_cnt = ent.zone_entry_count.get(ent.last_location, 1)
            existing = self.active_events.get(key)

            if existing is None:
                evt_type = self._base_event_type(ent.object_type, ent.last_location)
                if entry_cnt >= 2 and ent.object_type in VEHICLE_TYPES and "gate" in ent.last_location.lower():
                    evt_type = "REPEATED_VEHICLE_ENTRY"
                evt = EventRecord(
                    event_id=self._next_event_id(session_id),
                    session_id=session_id,
                    event_type=evt_type,
                    tracking_id=ent.tracking_id,
                    object_type=ent.object_type,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    duration=0.0,
                    location=ent.last_location,
                    description=f"{ent.object_type.title()} {ent.tracking_id} detected at {ent.last_location}.",
                    severity="NONE",
                    evidence_frame_ids=[frame_id],
                    status="DETECTED",
                    entry_count=entry_cnt,
                    confidence=ent.last_confidence or 0.9,
                )
                self.active_events[key] = evt
                updated_active.append(evt)
            else:
                existing.last_seen = timestamp
                existing.duration = round(
                    max(0.0, (existing.last_seen - existing.first_seen).total_seconds()), 1
                )
                existing.entry_count = max(existing.entry_count, entry_cnt)
                existing.confidence = max(existing.confidence, ent.last_confidence or 0.0)
                if frame_id not in existing.evidence_frame_ids:
                    existing.evidence_frame_ids.append(frame_id)
                if existing.status == "DETECTED" and len(existing.evidence_frame_ids) >= 2:
                    existing.status = "TRACKING"
                if existing.entry_count >= 2 and existing.object_type in VEHICLE_TYPES and "gate" in existing.location.lower():
                    existing.event_type = "REPEATED_VEHICLE_ENTRY"
                existing.description = (
                    f"{existing.object_type.title()} {existing.tracking_id} observed at "
                    f"{existing.location} for {existing.duration:.0f}s "
                    f"({len(existing.evidence_frame_ids)} frames, visit #{existing.entry_count})."
                )
                updated_active.append(existing)

        # Explicit simulated emergency / hazard event (consolidated under HAZ-SMK-01)
        if emergency_flag:
            ekey = self._active_key("HAZ-SMK-01", location)
            touched_keys.add(ekey)
            existing_emg = self.active_events.get(ekey)
            if existing_emg is None:
                evt = EventRecord(
                    event_id=self._next_event_id(session_id),
                    session_id=session_id,
                    event_type="EMERGENCY",
                    tracking_id="HAZ-SMK-01",
                    object_type="hazard",
                    first_seen=timestamp,
                    last_seen=timestamp,
                    duration=0.0,
                    location=location,
                    description=frame_description or f"Simulated emergency hazard detected at {location}.",
                    severity="CRITICAL",
                    evidence_frame_ids=[frame_id],
                    status="CONFIRMED",
                    entry_count=1,
                    confidence=0.98,
                )
                self.active_events[ekey] = evt
                updated_active.append(evt)
            else:
                existing_emg.last_seen = timestamp
                existing_emg.duration = round(
                    max(0.0, (timestamp - existing_emg.first_seen).total_seconds()), 1
                )
                if frame_id not in existing_emg.evidence_frame_ids:
                    existing_emg.evidence_frame_ids.append(frame_id)
                existing_emg.status = "CONFIRMED"
                updated_active.append(existing_emg)

        # Resolve events inactive beyond exit_timeout_seconds
        to_resolve: list[str] = []
        for key, evt in self.active_events.items():
            if key in touched_keys:
                continue
            gap = (timestamp - evt.last_seen).total_seconds()
            if gap > self.exit_timeout_seconds:
                to_resolve.append(key)

        for key in to_resolve:
            evt = self.active_events.pop(key)
            evt.status = "RESOLVED"
            self.completed_events.append(evt)
            newly_resolved.append(evt)

        return updated_active, newly_resolved

    def resolve_all(self) -> list[EventRecord]:
        resolved: list[EventRecord] = []
        for key in list(self.active_events.keys()):
            evt = self.active_events.pop(key)
            evt.status = "RESOLVED"
            self.completed_events.append(evt)
            resolved.append(evt)
        return resolved

    def snapshot(self) -> dict:
        return {
            "active_events": {k: v.model_dump(mode="json") for k, v in self.active_events.items()},
            "completed_events": [e.model_dump(mode="json") for e in self.completed_events],
            "event_seq": self._event_seq,
        }

    def restore(self, data: dict) -> None:
        self.active_events = {
            k: EventRecord.model_validate(v) for k, v in (data.get("active_events") or {}).items()
        }
        self.completed_events = [
            EventRecord.model_validate(e) for e in (data.get("completed_events") or [])
        ]
        self._event_seq = int(data.get("event_seq", 0))
