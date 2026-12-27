from __future__ import annotations

from typing import Any, Optional, TypedDict


class SentinelState(TypedDict, total=False):
    session_id: str
    session_name: str
    input_mode: str  # "synthetic" | "media"
    frame_index: int
    raw_input: dict[str, Any]
    current_frame: dict[str, Any]
    current_telemetry: dict[str, Any]
    telemetry_valid: bool
    telemetry_errors: list[str]
    telemetry_warnings: list[str]
    frame_missing: bool
    image_bytes: Optional[bytes]
    image_path: Optional[str]
    raw_detections: list[dict[str, Any]]
    visual_description: str
    description_provider: str
    external_ai_used: bool
    correlated_zone: str
    updated_entities: list[dict[str, Any]]
    active_events_step: list[dict[str, Any]]
    resolved_events_step: list[dict[str, Any]]
    rule_decisions: list[dict[str, Any]]
    new_alerts: list[dict[str, Any]]
    tracked_entities_snapshot: dict[str, Any]
    event_manager_snapshot: dict[str, Any]
    alert_manager_snapshot: dict[str, Any]
    detection_history: list[dict[str, Any]]
    processing_status: str
    errors: list[str]
    session_complete: bool
    session_summary: Optional[str]
