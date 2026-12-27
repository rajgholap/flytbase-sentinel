from __future__ import annotations

from unittest.mock import MagicMock

from agents.graph import build_sentinel_graph
from agents.nodes import SentinelRuntimeDeps
from config.settings import AppSettings
from database.base import DatabaseManager
from database.repository import SentinelRepository
from providers.base import AIResponse
from providers.builtin import BuiltinPythonProvider
from simulation.scenarios import get_scenario_by_id


def _make_repo(tmp_path):
    db = DatabaseManager(settings=AppSettings(sqlite_path=tmp_path / "graph_test.db"))
    db.run_migrations()
    return SentinelRepository(db)


def test_langgraph_runs_loitering_scenario_and_bypasses_external_ai(tmp_path):
    repo = _make_repo(tmp_path)
    scn = get_scenario_by_id("SCN04")
    assert scn is not None
    sid = "TEST-SCN04"
    repo.upsert_session(sid, scn.name, "synthetic", "RUNNING")

    deps = SentinelRuntimeDeps(repository=repo, provider=BuiltinPythonProvider(), external_ai_enabled=False)
    graph = build_sentinel_graph(deps)

    state = {
        "session_id": sid,
        "session_name": scn.name,
        "input_mode": "synthetic",
        "tracked_entities_snapshot": {},
        "event_manager_snapshot": {},
        "alert_manager_snapshot": {},
        "detection_history": [],
        "errors": [],
    }

    any_ext_used = False
    for idx, frame in enumerate(scn.frames):
        step_in = {
            **state,
            "frame_index": idx,
            "raw_input": frame.model_dump(),
            "session_complete": idx == len(scn.frames) - 1,
        }
        state = graph.invoke(step_in)
        any_ext_used = any_ext_used or bool(state.get("external_ai_used"))

    assert not any_ext_used
    assert state.get("session_summary")
    alerts = repo.list_alerts(session_id=sid)
    assert any(a["rule_name"] == "LOITERING" and a["severity"] == "HIGH" for a in alerts)


def test_langgraph_calls_optional_ai_when_enabled_and_sampled(tmp_path):
    repo = _make_repo(tmp_path)
    scn = get_scenario_by_id("SCN06")
    assert scn is not None
    sid = "TEST-SCN06"
    repo.upsert_session(sid, scn.name, "synthetic", "RUNNING")

    fake_provider = MagicMock()
    fake_provider.is_external = True
    fake_provider.provider_name = "gemini"
    fake_provider.can_make_call.return_value = True
    fake_provider.describe_frame.return_value = AIResponse(
        text="Mocked VLM description of intruder.",
        provider="gemini",
        model_name="gemini-2.5-flash",
        is_external=True,
        success=True,
    )
    fake_provider.summarize_session.return_value = AIResponse(
        text="Mocked session summary.",
        provider="gemini",
        model_name="gemini-2.5-flash",
        is_external=True,
        success=True,
    )

    deps = SentinelRuntimeDeps(repository=repo, provider=fake_provider, external_ai_enabled=True)
    graph = build_sentinel_graph(deps)

    out = graph.invoke(
        {
            "session_id": sid,
            "session_name": scn.name,
            "input_mode": "synthetic",
            "frame_index": 0,
            "raw_input": scn.frames[3].model_dump(),
            "session_complete": False,
        }
    )
    assert out["external_ai_used"] is True
    assert "Mocked VLM description" in out["visual_description"]
    fake_provider.describe_frame.assert_called_once()
