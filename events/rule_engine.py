from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel

from config.settings import SecurityRulesConfig, load_security_rules
from events.event_manager import EventRecord, SeverityLevel

SEVERITY_RANK: dict[str, int] = {
    "NONE": 0,
    "LOW": 1,
    "MEDIUM": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


class RuleDecision(BaseModel):
    rule_name: str
    triggered: bool
    event_type: str
    severity: SeverityLevel
    reason: str
    cooldown_seconds: float
    confidence: float


def get_rule_recommendation(rule_name: str, location: str = "property") -> str:
    """Return a deterministic, actionable operator recommendation for each security rule."""
    rn = (rule_name or "").upper()
    loc = location or "property"
    if rn == "AFTER_HOURS_INTRUSION":
        return (
            f"Immediate escalation: dispatch on-site security to {loc}, "
            "maintain continuous drone tracking, and prepare incident report for law enforcement."
        )
    if rn == "EMERGENCY":
        return (
            f"Safety emergency: alert fire/emergency services immediately, clear personnel near {loc}, "
            "and hold the drone at safe standoff altitude for situational overview."
        )
    if rn == "LOITERING":
        return (
            f"Send security guard to {loc} to verify visitor intent; "
            "keep camera locked on tracked entity until cleared."
        )
    if rn == "RESTRICTED_ZONE_ACCESS":
        return (
            f"Verify authorization/clearance for entry into {loc} and "
            "review linked evidence frames before downgrading."
        )
    if rn == "REPEATED_VEHICLE_ENTRY":
        return (
            f"Cross-check vehicle authorization/delivery logs at {loc} and "
            "inspect timestamps across repeated visits."
        )
    return "No action required — routine activity logged for historical reference."


def is_after_hours(ts: datetime, start_hour: int = 22, end_hour: int = 6) -> bool:
    hour = ts.hour
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return start_hour <= hour < end_hour


class SecurityRuleEngine:
    """Deterministic, YAML-configurable security rule engine.

    LLMs must never override or independently issue alerts from this engine.
    """

    def __init__(
        self,
        rules_config: SecurityRulesConfig | None = None,
        loitering_threshold_override: Optional[float] = None,
    ) -> None:
        self.cfg = rules_config or load_security_rules()
        self.loitering_threshold_override = loitering_threshold_override

    def evaluate(
        self,
        event: EventRecord,
        frame_timestamp: datetime,
        emergency_flag: bool = False,
        frame_description: str = "",
    ) -> list[RuleDecision]:
        decisions: list[RuleDecision] = []
        obj = event.object_type.lower()
        zone = event.location
        rules = self.cfg.rules

        # Rule 5: EMERGENCY — bind strictly to hazard event to prevent duplicate alerts per bystander
        emg_rule = rules.get("EMERGENCY")
        if emg_rule and emg_rule.enabled and event.object_type == "hazard":
            desc_low = (frame_description or "").lower()
            keyword_hit = any(kw.lower() in desc_low for kw in emg_rule.keywords)
            if emergency_flag or event.event_type == "EMERGENCY" or keyword_hit:
                decisions.append(
                    RuleDecision(
                        rule_name="EMERGENCY",
                        triggered=True,
                        event_type="EMERGENCY",
                        severity=emg_rule.severity,
                        reason=f"Explicit emergency/hazard indicator detected at {zone}.",
                        cooldown_seconds=emg_rule.cooldown_seconds,
                        confidence=min(0.99, event.confidence or 0.95),
                    )
                )

        # Rule 2: AFTER_HOURS_INTRUSION (supersedes daytime RESTRICTED_ZONE_ACCESS)
        ah_rule = rules.get("AFTER_HOURS_INTRUSION")
        after_hours_hit = False
        if ah_rule and ah_rule.enabled:
            sh = ah_rule.start_hour if ah_rule.start_hour is not None else self.cfg.after_hours.start_hour
            eh = ah_rule.end_hour if ah_rule.end_hour is not None else self.cfg.after_hours.end_hour
            if (
                obj in ah_rule.object_types
                and zone in ah_rule.zones
                and is_after_hours(frame_timestamp, sh, eh)
            ):
                after_hours_hit = True
                decisions.append(
                    RuleDecision(
                        rule_name="AFTER_HOURS_INTRUSION",
                        triggered=True,
                        event_type="AFTER_HOURS_INTRUSION",
                        severity=ah_rule.severity,
                        reason=(
                            f"Person {event.tracking_id} detected inside {zone} at "
                            f"{frame_timestamp.strftime('%H:%M:%S')} (after-hours {sh:02d}:00-{eh:02d}:00)."
                        ),
                        cooldown_seconds=ah_rule.cooldown_seconds,
                        confidence=event.confidence,
                    )
                )

        # Rule 4: RESTRICTED_ZONE_ACCESS (daytime)
        rz_rule = rules.get("RESTRICTED_ZONE_ACCESS")
        if rz_rule and rz_rule.enabled and not after_hours_hit:
            if obj in rz_rule.object_types and zone in rz_rule.zones:
                decisions.append(
                    RuleDecision(
                        rule_name="RESTRICTED_ZONE_ACCESS",
                        triggered=True,
                        event_type="RESTRICTED_ZONE_ACCESS",
                        severity=rz_rule.severity,
                        reason=f"Person {event.tracking_id} entered restricted area '{zone}'.",
                        cooldown_seconds=rz_rule.cooldown_seconds,
                        confidence=event.confidence,
                    )
                )

        # Rule 1: LOITERING
        loit_rule = rules.get("LOITERING")
        if loit_rule and loit_rule.enabled:
            threshold = (
                self.loitering_threshold_override
                if self.loitering_threshold_override is not None
                else loit_rule.duration_threshold_seconds
            )
            if (
                obj in loit_rule.object_types
                and zone in loit_rule.zones
                and event.duration > threshold
            ):
                decisions.append(
                    RuleDecision(
                        rule_name="LOITERING",
                        triggered=True,
                        event_type="LOITERING",
                        severity=loit_rule.severity,
                        reason=(
                            f"Person {event.tracking_id} stayed near {zone} for "
                            f"{event.duration:.0f}s (threshold > {threshold:.0f}s)."
                        ),
                        cooldown_seconds=loit_rule.cooldown_seconds,
                        confidence=event.confidence,
                    )
                )

        # Rule 3: REPEATED_VEHICLE_ENTRY
        rpt_rule = rules.get("REPEATED_VEHICLE_ENTRY")
        if rpt_rule and rpt_rule.enabled:
            if (
                obj in rpt_rule.object_types
                and zone in rpt_rule.zones
                and event.entry_count >= rpt_rule.min_entries
            ):
                decisions.append(
                    RuleDecision(
                        rule_name="REPEATED_VEHICLE_ENTRY",
                        triggered=True,
                        event_type="REPEATED_VEHICLE_ENTRY",
                        severity=rpt_rule.severity,
                        reason=(
                            f"Vehicle {event.tracking_id} entered {zone} "
                            f"{event.entry_count} times during the session."
                        ),
                        cooldown_seconds=rpt_rule.cooldown_seconds,
                        confidence=event.confidence,
                    )
                )

        # Elevate event metadata if any rule matched
        if decisions:
            best = max(decisions, key=lambda d: SEVERITY_RANK.get(d.severity, 0))
            event.event_type = best.event_type
            event.severity = best.severity
            if event.status in ("DETECTED", "TRACKING"):
                event.status = "CONFIRMED"

        return decisions
