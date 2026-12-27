from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agents.nodes import SentinelRuntimeDeps, make_nodes
from agents.state import SentinelState


def build_sentinel_graph(deps: SentinelRuntimeDeps):
    """Compile the single 13-node stateful LangGraph workflow for FlytBase Sentinel."""
    nodes = make_nodes(deps)
    graph = StateGraph(SentinelState)

    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "ingest_input")
    graph.add_edge("ingest_input", "validate_telemetry")

    def route_after_telemetry(state: SentinelState) -> str:
        if not state.get("telemetry_valid", True):
            return "persist_observations"
        return "extract_frames"

    graph.add_conditional_edges(
        "validate_telemetry",
        route_after_telemetry,
        {
            "persist_observations": "persist_observations",
            "extract_frames": "extract_frames",
        },
    )

    def route_after_extract(state: SentinelState) -> str:
        if state.get("frame_missing", False):
            return "persist_observations"
        return "detect_objects"

    graph.add_conditional_edges(
        "extract_frames",
        route_after_extract,
        {
            "persist_observations": "persist_observations",
            "detect_objects": "detect_objects",
        },
    )

    def route_optional_ai(state: SentinelState) -> str:
        interval = max(1, deps.guardrails.frame_sample_interval)
        idx = int(state.get("frame_index", 0))
        if (
            deps.external_ai_enabled
            and deps.provider.is_external
            and deps.provider.can_make_call()
            and (idx % interval == 0)
        ):
            return "optional_visual_understanding"
        return "correlate_telemetry"

    graph.add_conditional_edges(
        "detect_objects",
        route_optional_ai,
        {
            "optional_visual_understanding": "optional_visual_understanding",
            "correlate_telemetry": "correlate_telemetry",
        },
    )

    graph.add_edge("optional_visual_understanding", "correlate_telemetry")
    graph.add_edge("correlate_telemetry", "update_entity_tracking")
    graph.add_edge("update_entity_tracking", "detect_events")
    graph.add_edge("detect_events", "evaluate_security_rules")
    graph.add_edge("evaluate_security_rules", "generate_alerts")
    graph.add_edge("generate_alerts", "persist_observations")
    graph.add_edge("persist_observations", "update_context")

    def route_after_context(state: SentinelState) -> str:
        if state.get("session_complete", False):
            return "generate_session_summary"
        return END

    graph.add_conditional_edges(
        "update_context",
        route_after_context,
        {
            "generate_session_summary": "generate_session_summary",
            END: END,
        },
    )
    graph.add_edge("generate_session_summary", END)

    return graph.compile()
