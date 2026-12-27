from __future__ import annotations

from datetime import datetime, timedelta

from events.alert_manager import AlertManager
from events.event_manager import EventRecord
from events.rule_engine import RuleDecision


def test_alert_deduplication_and_cooldown():
    mgr = AlertManager()
    t0 = datetime(2026, 12, 26, 12, 0, 0)
    evt = EventRecord(
        event_id="S1-EVT-001",
        session_id="S1",
        event_type="LOITERING",
        tracking_id="PER-1",
        object_type="person",
        first_seen=t0,
        last_seen=t0 + timedelta(seconds=35),
        duration=35.0,
        location="Main Gate",
        description="Loitering",
        severity="HIGH",
        evidence_frame_ids=["F1", "F2"],
        status="CONFIRMED",
    )
    dec = RuleDecision(
        rule_name="LOITERING",
        triggered=True,
        event_type="LOITERING",
        severity="HIGH",
        reason="Stayed 35s",
        cooldown_seconds=60.0,
        confidence=0.92,
    )

    first = mgr.process_decisions("S1", evt, [dec], t0 + timedelta(seconds=35))
    assert len(first) == 1
    assert first[0].supporting_frame_ids == ["F1", "F2"]

    # Same event + rule -> deduplicated
    second = mgr.process_decisions("S1", evt, [dec], t0 + timedelta(seconds=40))
    assert second == []

    # Different event but within 60s cooldown for same (rule, tracking_id, location) -> suppressed
    evt2 = evt.model_copy(update={"event_id": "S1-EVT-002"})
    third = mgr.process_decisions("S1", evt2, [dec], t0 + timedelta(seconds=55))
    assert third == []

    # After cooldown expires -> allowed
    fourth = mgr.process_decisions("S1", evt2, [dec], t0 + timedelta(seconds=100))
    assert len(fourth) == 1
