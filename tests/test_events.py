from __future__ import annotations

from datetime import datetime, timedelta

from events.event_manager import EventManager
from events.rule_engine import SecurityRuleEngine
from vision.tracker import EntityTracker


def _run_sequence(frames_data: list[tuple[int, str, list[dict], bool, str]], base_ts: datetime):
    tracker = EntityTracker(max_gap_seconds=12.0)
    ev_mgr = EventManager(exit_timeout_seconds=15.0)
    rule_eng = SecurityRuleEngine()
    all_decisions = []
    for offset_s, zone, dets, emg, desc in frames_data:
        ts = base_ts + timedelta(seconds=offset_s)
        fid = f"F{offset_s:03d}"
        ents = tracker.update(dets, fid, ts, zone)
        active, _ = ev_mgr.update_from_entities(
            "S1", ents, fid, ts, zone, emergency_flag=emg, frame_description=desc
        )
        for evt in active:
            all_decisions.extend(rule_eng.evaluate(evt, ts, emergency_flag=emg, frame_description=desc))
    ev_mgr.resolve_all()
    return ev_mgr, all_decisions


def test_loitering_rule_triggers_after_30s():
    base = datetime(2026, 12, 26, 11, 0, 0)
    seq = [
        (s, "Main Gate", [{"tracking_id": "PER-1", "object_type": "person", "confidence": 0.9}], False, "")
        for s in range(0, 41, 5)
    ]
    ev_mgr, decs = _run_sequence(seq, base)
    assert len(ev_mgr.completed_events) == 1
    assert ev_mgr.completed_events[0].duration == 40.0
    assert any(d.rule_name == "LOITERING" and d.severity == "HIGH" for d in decs)


def test_after_hours_intrusion_triggers_critical():
    base = datetime(2026, 12, 26, 23, 15, 0)
    seq = [
        (0, "Restricted Zone", [{"tracking_id": "PER-2", "object_type": "person", "confidence": 0.94}], False, ""),
        (5, "Restricted Zone", [{"tracking_id": "PER-2", "object_type": "person", "confidence": 0.94}], False, ""),
    ]
    _, decs = _run_sequence(seq, base)
    assert any(d.rule_name == "AFTER_HOURS_INTRUSION" and d.severity == "CRITICAL" for d in decs)
    assert not any(d.rule_name == "RESTRICTED_ZONE_ACCESS" for d in decs)


def test_daytime_restricted_zone_triggers_high():
    base = datetime(2026, 12, 26, 14, 0, 0)
    seq = [(0, "Restricted Zone", [{"tracking_id": "PER-3", "object_type": "person", "confidence": 0.9}], False, "")]
    _, decs = _run_sequence(seq, base)
    assert any(d.rule_name == "RESTRICTED_ZONE_ACCESS" and d.severity == "HIGH" for d in decs)


def test_emergency_triggers_critical():
    base = datetime(2026, 12, 26, 13, 0, 0)
    seq = [(0, "Warehouse", [], True, "Simulated smoke and fire hazard")]
    _, decs = _run_sequence(seq, base)
    assert any(d.rule_name == "EMERGENCY" and d.severity == "CRITICAL" for d in decs)


def test_normal_pedestrian_produces_no_alerts():
    base = datetime(2026, 12, 26, 13, 0, 0)
    seq = [
        (0, "Parking Area", [{"tracking_id": "PER-8", "object_type": "person", "confidence": 0.9}], False, ""),
        (5, "Garage", [{"tracking_id": "PER-8", "object_type": "person", "confidence": 0.9}], False, ""),
    ]
    _, decs = _run_sequence(seq, base)
    assert decs == []


def test_repeated_vehicle_entry_triggers_medium():
    base = datetime(2026, 12, 26, 10, 0, 0)
    seq = [
        (0, "Main Gate", [{"tracking_id": "VEH-1", "object_type": "truck", "confidence": 0.94}], False, ""),
        (10, "Warehouse", [], False, ""),
        (25, "Main Gate", [{"tracking_id": "VEH-1", "object_type": "truck", "confidence": 0.95}], False, ""),
    ]
    _, decs = _run_sequence(seq, base)
    assert any(d.rule_name == "REPEATED_VEHICLE_ENTRY" and d.severity == "MEDIUM" for d in decs)


def test_normal_vehicle_entry_and_exit_produces_no_alert():
    base = datetime(2026, 12, 26, 10, 0, 0)
    seq = [
        (0, "Main Gate", [{"tracking_id": "VEH-1", "object_type": "car", "confidence": 0.94, "attributes": {"direction": "entry"}}], False, ""),
        (10, "Parking Area", [{"tracking_id": "VEH-1", "object_type": "car", "confidence": 0.94, "attributes": {"direction": "transit"}}], False, ""),
        (20, "Main Gate", [{"tracking_id": "VEH-1", "object_type": "car", "confidence": 0.94, "attributes": {"direction": "exit"}}], False, ""),
    ]
    _, decs = _run_sequence(seq, base)
    assert decs == []


def test_emergency_with_bystander_emits_single_hazard_decision():
    base = datetime(2026, 12, 26, 13, 0, 0)
    seq = [
        (0, "Warehouse", [{"tracking_id": "PER-EMG", "object_type": "person", "confidence": 0.91}], True, "Simulated smoke"),
    ]
    _, decs = _run_sequence(seq, base)
    assert len(decs) == 1
    assert decs[0].rule_name == "EMERGENCY"


def test_alert_raised_at_midnight():
    """Explicit test matching assignment PDF example: 'alert raised at midnight'."""
    from events.rule_engine import get_rule_recommendation

    midnight = datetime(2026, 12, 27, 0, 0, 0)
    seq = [
        (0, "Restricted Zone", [{"tracking_id": "PER-MID", "object_type": "person", "confidence": 0.95}], False, ""),
    ]
    _, decs = _run_sequence(seq, midnight)
    assert any(d.rule_name == "AFTER_HOURS_INTRUSION" and d.severity == "CRITICAL" for d in decs)
    rec = get_rule_recommendation("AFTER_HOURS_INTRUSION", "Restricted Zone")
    assert "Restricted Zone" in rec and "Immediate" in rec


def test_truck_logged_correctly():
    """Explicit test matching assignment PDF example: 'truck logged correctly'."""
    base = datetime(2026, 12, 26, 12, 0, 0)
    seq = [
        (0, "Garage", [{"tracking_id": "TRK-42", "object_type": "truck", "confidence": 0.96}], False, ""),
        (5, "Garage", [{"tracking_id": "TRK-42", "object_type": "truck", "confidence": 0.95}], False, ""),
    ]
    ev_mgr, decs = _run_sequence(seq, base)
    assert len(ev_mgr.completed_events) == 1
    evt = ev_mgr.completed_events[0]
    assert evt.tracking_id == "TRK-42"
    assert evt.object_type == "truck"
    assert evt.location == "Garage"
    assert evt.duration == 5.0
    assert decs == []
