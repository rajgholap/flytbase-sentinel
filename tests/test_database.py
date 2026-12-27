from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock

from config.settings import AppSettings
from database.base import DatabaseManager, _normalize_postgres_url
from database.repository import SentinelRepository
from storage.local_storage import LocalTempStorage


def test_sqlite_migrations_persistence_and_search(tmp_path):
    db_file = tmp_path / "test_sentinel.db"
    db = DatabaseManager(settings=AppSettings(sqlite_path=db_file))
    applied = db.run_migrations()
    assert "001_initial" in applied
    # Running again is idempotent and does not drop tables
    assert db.run_migrations() == []

    health = db.health_check()
    assert health["healthy"] is True
    assert health["provider"] == "sqlite"

    repo = SentinelRepository(db)
    now = datetime(2026, 12, 26, 11, 0, 0)
    repo.upsert_session("S1", "Test Session", "synthetic", "RUNNING", started_at=now)
    repo.save_frame(
        {
            "frame_id": "S1-F001",
            "session_id": "S1",
            "timestamp": now,
            "location": "Main Gate",
            "latitude": 18.5198,
            "longitude": 73.8567,
            "altitude": 28.0,
            "description": "Truck entering gate",
            "input_source": "synthetic",
        }
    )
    repo.save_detections(
        [
            {
                "detection_id": "D1",
                "frame_id": "S1-F001",
                "object_type": "truck",
                "tracking_id": "VEH-99",
                "confidence": 0.95,
                "bounding_box": [10, 20, 100, 120],
            }
        ]
    )
    repo.upsert_event(
        {
            "event_id": "E1",
            "session_id": "S1",
            "event_type": "REPEATED_VEHICLE_ENTRY",
            "tracking_id": "VEH-99",
            "first_seen": now,
            "last_seen": now,
            "duration": 10.0,
            "location": "Main Gate",
            "description": "Truck re-entered",
            "severity": "MEDIUM",
            "evidence_frame_ids": ["S1-F001"],
            "status": "CONFIRMED",
        }
    )
    created = repo.save_alert(
        {
            "alert_id": "A1",
            "event_id": "E1",
            "severity": "MEDIUM",
            "rule_name": "REPEATED_VEHICLE_ENTRY",
            "alert_message": "Repeated entry detected",
            "timestamp": now,
            "location": "Main Gate",
            "tracking_id": "VEH-99",
            "supporting_frame_ids": ["S1-F001"],
            "confidence": 0.95,
        }
    )
    assert created is True
    # Duplicate alert ID rejected
    assert repo.save_alert(
        {
            "alert_id": "A1",
            "event_id": "E1",
            "severity": "MEDIUM",
            "rule_name": "REPEATED_VEHICLE_ENTRY",
            "alert_message": "Duplicate",
            "timestamp": now,
        }
    ) is False

    frames = repo.search_frames(object_type="truck", location="Main Gate")
    assert len(frames) == 1
    assert frames[0]["detections"][0]["tracking_id"] == "VEH-99"

    assert repo.acknowledge_alert("A1") is True
    alerts = repo.list_alerts(status="ACKNOWLEDGED")
    assert len(alerts) == 1

    metrics = repo.get_overview_metrics("S1")
    assert metrics == {
        "total_frames": 1,
        "total_detections": 1,
        "total_events": 1,
        "active_alerts": 0,
        "critical_alerts": 0,
    }


def test_neon_url_normalization():
    url = _normalize_postgres_url("postgres://user:pass@ep-cool.neon.tech/neondb")
    assert url.startswith("postgresql+psycopg2://")
    assert "sslmode=require" in url


def test_local_temp_storage_roundtrip(tmp_path):
    store = LocalTempStorage(tmp_path)
    ref = store.save_bytes("session1/frame1.jpg", b"jpegdata")
    assert store.load_bytes(ref) == b"jpegdata"
    assert store.delete(ref) is True
    assert store.load_bytes(ref) is None
