from __future__ import annotations

from datetime import datetime, timedelta

from vision.tracker import EntityTracker


def test_entity_tracker_occlusion_gap_keeps_single_visit():
    tracker = EntityTracker(max_gap_seconds=12.0)
    t0 = datetime(2026, 12, 26, 10, 0, 0)

    tracker.update([{"tracking_id": "PER-1", "object_type": "person", "confidence": 0.9}], "F1", t0, "Main Gate")
    # Missing for 8 seconds (<= 12s tolerance)
    tracker.update([], "F2", t0 + timedelta(seconds=4), "Main Gate")
    tracker.update([{"tracking_id": "PER-1", "object_type": "person", "confidence": 0.92}], "F3", t0 + timedelta(seconds=8), "Main Gate")

    ent = tracker.entities["PER-1"]
    assert ent.zone_entry_count["Main Gate"] == 1
    assert ent.zone_duration("Main Gate") == 8.0
    assert ent.frame_ids == ["F1", "F3"]


def test_entity_tracker_detects_repeated_vehicle_entry():
    tracker = EntityTracker(max_gap_seconds=12.0)
    t0 = datetime(2026, 12, 26, 10, 0, 0)

    tracker.update([{"tracking_id": "VEH-1", "object_type": "truck", "confidence": 0.95}], "F1", t0, "Main Gate")
    # Leaves for 30 seconds (> 12s gap)
    tracker.update([], "F2", t0 + timedelta(seconds=20), "Main Gate")
    tracker.update([{"tracking_id": "VEH-1", "object_type": "truck", "confidence": 0.94}], "F3", t0 + timedelta(seconds=30), "Main Gate")

    ent = tracker.entities["VEH-1"]
    assert ent.zone_entry_count["Main Gate"] == 2
