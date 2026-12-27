from __future__ import annotations

from datetime import datetime, timedelta

from assistant.query_engine import answer_question
from config.settings import AppSettings
from database.base import DatabaseManager
from database.repository import SentinelRepository
from evaluation.experiments import run_all_experiments


def _seeded_repo(tmp_path):
    db = DatabaseManager(settings=AppSettings(sqlite_path=tmp_path / "ast.db"))
    db.run_migrations()
    repo = SentinelRepository(db)
    t0 = datetime(2026, 12, 26, 23, 20, 0)
    repo.upsert_session("S1", "Night Watch", "synthetic", "COMPLETED", started_at=t0)
    repo.save_frame(
        {
            "frame_id": "S1-F001",
            "session_id": "S1",
            "timestamp": t0,
            "location": "Restricted Zone",
            "input_source": "synthetic",
            "description": "Night intrusion",
        }
    )
    repo.save_detections(
        [
            {
                "detection_id": "D1",
                "frame_id": "S1-F001",
                "object_type": "truck",
                "tracking_id": "VEH-TRK-1",
                "confidence": 0.94,
            }
        ]
    )
    repo.upsert_event(
        {
            "event_id": "E1",
            "session_id": "S1",
            "event_type": "AFTER_HOURS_INTRUSION",
            "tracking_id": "PER-INTR-1",
            "first_seen": t0,
            "last_seen": t0 + timedelta(seconds=20),
            "duration": 20.0,
            "location": "Restricted Zone",
            "description": "Intruder at night",
            "severity": "CRITICAL",
            "evidence_frame_ids": ["S1-F001"],
            "status": "RESOLVED",
        }
    )
    repo.save_alert(
        {
            "alert_id": "A1",
            "event_id": "E1",
            "severity": "CRITICAL",
            "rule_name": "AFTER_HOURS_INTRUSION",
            "alert_message": "Person inside Restricted Zone after hours",
            "timestamp": t0,
            "location": "Restricted Zone",
            "tracking_id": "PER-INTR-1",
            "supporting_frame_ids": ["S1-F001"],
            "confidence": 0.94,
        }
    )
    return repo


def test_assistant_grounding_empty_db(tmp_path):
    db = DatabaseManager(settings=AppSettings(sqlite_path=tmp_path / "empty.db"))
    db.run_migrations()
    repo = SentinelRepository(db)
    ans = answer_question(repo, "Show critical alerts")
    assert "No CRITICAL alerts" in ans.answer
    assert ans.evidence_count == 0


def test_assistant_answers_seeded_queries(tmp_path):
    repo = _seeded_repo(tmp_path)
    crit = answer_question(repo, "Show critical alerts", session_id="S1")
    assert "AFTER_HOURS_INTRUSION" in crit.answer
    assert crit.evidence_count == 1

    rz = answer_question(repo, "Did anyone enter the restricted zone?", session_id="S1")
    assert "Yes" in rz.answer

    veh = answer_question(repo, "How many vehicles entered today?", session_id="S1")
    assert "1 unique vehicle" in veh.answer

    summ = answer_question(repo, "Summarise this monitoring session", session_id="S1")
    assert "Night Watch" in summ.answer

    objs = answer_question(repo, "What objects were in the video?", session_id="S1")
    assert objs.intent == "object_inventory"
    assert "truck" in objs.answer
    assert "VEH-TRK-1" in objs.answer

    # Normal natural questions: greeting, tracking ID, open alerts, stats
    hi = answer_question(repo, "Hi", session_id="S1")
    assert hi.intent == "help_greeting"
    ent = answer_question(repo, "Where did PER-INTR-1 go?", session_id="S1")
    assert ent.intent == "entity_lookup" and "Restricted Zone" in ent.answer
    op = answer_question(repo, "Show open alerts", session_id="S1")
    assert op.intent == "alerts_lookup" and op.evidence_count == 1
    stats = answer_question(repo, "How many frames are stored?", session_id="S1")
    assert stats.intent == "metrics_lookup" and "1 frame(s)" in stats.answer


def test_one_sentence_summary_helper(tmp_path):
    from assistant.summarizer import build_one_sentence_summary, collect_session_facts

    repo = _seeded_repo(tmp_path)
    facts = collect_session_facts(repo, session_id="S1")
    one_liner = build_one_sentence_summary(facts)
    assert one_liner.count(".") == 1
    assert "Restricted Zone" in one_liner
    assert "1 alert(s)" in one_liner


def test_session_pdf_incident_report_generation(tmp_path):
    from assistant.pdf_report import build_session_pdf_bytes
    from assistant.summarizer import build_one_sentence_summary, build_session_summary

    repo = _seeded_repo(tmp_path)
    detailed, facts = build_session_summary(repo, session_id="S1")
    one_liner = build_one_sentence_summary(facts)
    alerts = repo.list_alerts(session_id="S1")
    pdf_bytes = build_session_pdf_bytes(facts, one_liner, detailed, alerts)
    assert pdf_bytes[:4] == b"%PDF"
    assert len(pdf_bytes) > 1500


def test_experiments_run_cleanly():
    res = run_all_experiments()
    assert res["experiment_1"]["event_reduction_pct"] > 0
    assert res["experiment_2"]["total_raw_detections"] > res["experiment_2"]["total_consolidated_events"]
    assert len(res["experiment_3"]["results"]) == 5
    assert "SKIPPED" in res["experiment_4_providers"]["status"]


def test_smart_router_separates_db_and_web_queries(tmp_path):
    from unittest.mock import patch

    from assistant.query_engine import should_route_to_web
    from assistant.web_search import WebSearchResponse, WebSearchResult

    # Property / DB questions must NEVER route to the web
    assert should_route_to_web("Did anyone enter the restricted zone?") is False
    assert should_route_to_web("Where did VEH-001 go?") is False
    assert should_route_to_web("What objects were in the video?") is False
    assert should_route_to_web("Show critical alerts") is False

    # External knowledge / regulation / definition questions route to web search
    assert should_route_to_web("What is ByteTrack tracking?") is True
    assert should_route_to_web("What's warehouse?") is True
    assert should_route_to_web("Define loitering") is True
    assert should_route_to_web("What happened at Warehouse?") is False
    assert should_route_to_web("What is in the warehouse?") is False
    assert should_route_to_web("FAA Part 107 night drone flying rules") is True
    assert should_route_to_web("DGCA drone altitude limit in India") is True

    repo = _seeded_repo(tmp_path)
    fake_ws = WebSearchResponse(
        query="What is ByteTrack?",
        success=True,
        results=[
            WebSearchResult(
                title="ByteTrack Paper",
                url="https://example.com/bytetrack",
                snippet="Multi-object tracking by associating every detection box.",
            )
        ],
    )
    with patch("assistant.web_search.search_web_ddg", return_value=fake_ws):
        ans = answer_question(repo, "What is ByteTrack?", session_id="S1", web_search_enabled=True)
        assert ans.route == "web_search"
        assert len(ans.web_sources) == 1
        assert ans.web_sources[0]["url"] == "https://example.com/bytetrack"

    # When web search toggle is disabled, falls back cleanly to DB grounding notice
    off_ans = answer_question(repo, "What is ByteTrack?", session_id="S1", web_search_enabled=False)
    assert off_ans.route == "database"
