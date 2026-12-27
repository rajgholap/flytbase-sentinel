from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

VEHICLE_TYPES = {"car", "truck", "bus", "motorcycle", "bicycle"}


class TrackedEntity(BaseModel):
    tracking_id: str
    object_type: str
    first_seen: datetime
    last_seen: datetime
    last_location: str
    frame_ids: list[str] = Field(default_factory=list)
    total_frames: int = 0
    zone_entry_count: dict[str, int] = Field(default_factory=dict)
    zone_first_seen: dict[str, datetime] = Field(default_factory=dict)
    zone_last_seen: dict[str, datetime] = Field(default_factory=dict)
    is_active: bool = True
    gap_seconds: float = 0.0
    last_confidence: float = 0.0
    attributes: dict[str, Any] = Field(default_factory=dict)

    def zone_duration(self, zone: str) -> float:
        first = self.zone_first_seen.get(zone)
        last = self.zone_last_seen.get(zone)
        if not first or not last:
            return 0.0
        return max(0.0, (last - first).total_seconds())


class EntityTracker:
    """Maintains cross-frame entity state, occlusion gap tolerance, and re-entry counts."""

    def __init__(self, max_gap_seconds: float = 12.0) -> None:
        self.max_gap_seconds = max_gap_seconds
        self.entities: dict[str, TrackedEntity] = {}
        self._fallback_counter = 0

    def _assign_id(self, det: dict[str, Any]) -> str:
        tid = det.get("tracking_id")
        if tid:
            return str(tid)
        self._fallback_counter += 1
        return f"TRK-{self._fallback_counter:03d}"

    def update(
        self,
        detections: list[dict[str, Any]],
        frame_id: str,
        timestamp: datetime,
        location: str,
    ) -> list[TrackedEntity]:
        """Update tracker state for one frame and return entities updated in this frame."""
        seen_ids: set[str] = set()
        updated: list[TrackedEntity] = []

        for det in detections:
            tid = self._assign_id(det)
            seen_ids.add(tid)
            obj_type = str(det.get("object_type", "object")).lower()
            conf = float(det.get("confidence", 0.0))
            attrs = dict(det.get("attributes") or {})

            existing = self.entities.get(tid)
            if existing is None:
                ent = TrackedEntity(
                    tracking_id=tid,
                    object_type=obj_type,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    last_location=location,
                    frame_ids=[frame_id],
                    total_frames=1,
                    zone_entry_count={location: 1},
                    zone_first_seen={location: timestamp},
                    zone_last_seen={location: timestamp},
                    is_active=True,
                    gap_seconds=0.0,
                    last_confidence=conf,
                    attributes=attrs,
                )
                self.entities[tid] = ent
                updated.append(ent)
            else:
                gap = max(0.0, (timestamp - existing.last_seen).total_seconds())
                returned_after_gap = (not existing.is_active) or (gap > self.max_gap_seconds)
                changed_zone = existing.last_location != location

                if (changed_zone or returned_after_gap) and attrs.get("direction") != "exit":
                    existing.zone_entry_count[location] = (
                        existing.zone_entry_count.get(location, 0) + 1
                    )
                    existing.zone_first_seen[location] = timestamp
                elif location not in existing.zone_first_seen:
                    existing.zone_first_seen[location] = timestamp

                existing.zone_last_seen[location] = timestamp
                existing.last_seen = timestamp
                existing.last_location = location
                existing.is_active = True
                existing.gap_seconds = 0.0
                existing.last_confidence = conf
                if frame_id not in existing.frame_ids:
                    existing.frame_ids.append(frame_id)
                existing.total_frames += 1
                existing.attributes.update(attrs)
                updated.append(existing)

        # Mark entities missing longer than max_gap_seconds as inactive (eligible for re-entry)
        for tid, ent in self.entities.items():
            if tid in seen_ids:
                continue
            gap = max(0.0, (timestamp - ent.last_seen).total_seconds())
            ent.gap_seconds = gap
            if gap > self.max_gap_seconds:
                ent.is_active = False

        return updated

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return {k: v.model_dump(mode="json") for k, v in self.entities.items()}

    def restore(self, data: dict[str, dict[str, Any]]) -> None:
        self.entities = {k: TrackedEntity.model_validate(v) for k, v in data.items()}
