from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from events.event_manager import EventRecord, SeverityLevel
from events.rule_engine import RuleDecision, get_rule_recommendation

AlertStatus = Literal["OPEN", "ACKNOWLEDGED"]


class AlertRecord(BaseModel):
    alert_id: str
    event_id: str
    severity: SeverityLevel
    rule_name: str
    alert_message: str
    recommendation: str = ""
    timestamp: datetime
    location: str
    tracking_id: str
    supporting_frame_ids: list[str] = Field(default_factory=list)
    confidence: float
    uncertainty_note: str = "Rule-derived deterministic alert."
    status: AlertStatus = "OPEN"
    acknowledged_at: Optional[datetime] = None


class AlertManager:
    """Handles alert creation, duplicate prevention, and cooldown enforcement."""

    def __init__(self) -> None:
        self.cooldowns: dict[str, datetime] = {}
        self.fired_event_rules: set[str] = set()
        self._seq = 0

    def _next_id(self, session_id: str) -> str:
        self._seq += 1
        return f"{session_id}-ALT-{self._seq:03d}"

    def process_decisions(
        self,
        session_id: str,
        event: EventRecord,
        decisions: list[RuleDecision],
        timestamp: datetime,
    ) -> list[AlertRecord]:
        created: list[AlertRecord] = []
        for dec in decisions:
            if not dec.triggered or dec.severity == "NONE":
                continue

            event_rule_key = f"{event.event_id}::{dec.rule_name}"
            if event_rule_key in self.fired_event_rules:
                continue

            cd_key = f"{dec.rule_name}::{event.tracking_id}::{event.location}"
            last_fired = self.cooldowns.get(cd_key)
            if last_fired is not None:
                elapsed = (timestamp - last_fired).total_seconds()
                if elapsed < dec.cooldown_seconds:
                    continue

            alert = AlertRecord(
                alert_id=self._next_id(session_id),
                event_id=event.event_id,
                severity=dec.severity,
                rule_name=dec.rule_name,
                alert_message=dec.reason,
                recommendation=get_rule_recommendation(dec.rule_name, event.location),
                timestamp=timestamp,
                location=event.location,
                tracking_id=event.tracking_id,
                supporting_frame_ids=list(event.evidence_frame_ids),
                confidence=round(float(dec.confidence), 3),
                uncertainty_note=(
                    "High certainty deterministic rule hit."
                    if dec.confidence >= 0.85
                    else "Moderate confidence detection; human review recommended."
                ),
            )
            self.cooldowns[cd_key] = timestamp
            self.fired_event_rules.add(event_rule_key)
            created.append(alert)

        return created

    def snapshot(self) -> dict:
        return {
            "cooldowns": {k: v.isoformat() for k, v in self.cooldowns.items()},
            "fired_event_rules": sorted(self.fired_event_rules),
            "seq": self._seq,
        }

    def restore(self, data: dict) -> None:
        self.cooldowns = {
            k: datetime.fromisoformat(v) for k, v in (data.get("cooldowns") or {}).items()
        }
        self.fired_event_rules = set(data.get("fired_event_rules") or [])
        self._seq = int(data.get("seq", 0))
