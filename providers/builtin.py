from __future__ import annotations

from typing import Any, Optional

from providers.base import AIResponse, BaseAIProvider, ProviderStatus


class BuiltinPythonProvider(BaseAIProvider):
    """Default deterministic Python reasoning provider requiring zero API keys."""

    def __init__(self, model_name: str = "deterministic-python-v1", **_: Any) -> None:
        super().__init__(model_name=model_name, api_key=None)

    @property
    def provider_name(self) -> str:
        return "builtin"

    def validate_config(self) -> ProviderStatus:
        return ProviderStatus(
            provider=self.provider_name,
            model_name=self.model_name,
            connected=True,
            status_label="Active (Built-in)",
            message="Deterministic Python reasoning engine ready (no API key required).",
        )

    def test_connection(self) -> ProviderStatus:
        return self.validate_config()

    def describe_frame(
        self,
        context: dict[str, Any],
        image_bytes: Optional[bytes] = None,
    ) -> AIResponse:
        zone = context.get("location") or "Unknown Zone"
        dets = context.get("detections") or []
        src = context.get("input_source", "synthetic")
        base_desc = context.get("description") or ""
        if base_desc:
            text = base_desc
        elif dets:
            summary_parts = [f"{d.get('object_type')} ({d.get('tracking_id', 'untracked')})" for d in dets]
            text = f"[{src.upper()}] {zone}: detected {', '.join(summary_parts)}."
        else:
            text = f"[{src.upper()}] {zone}: no target objects detected in this frame."
        return AIResponse(
            text=text,
            provider=self.provider_name,
            model_name=self.model_name,
            is_external=False,
        )

    def interpret_event(
        self,
        event: dict[str, Any],
        sample_frames: Optional[list[bytes]] = None,
    ) -> AIResponse:
        text = (
            f"Rule-derived event {event.get('event_type')} involving "
            f"{event.get('tracking_id')} at {event.get('location')} "
            f"for {float(event.get('duration', 0.0)):.0f}s "
            f"(severity: {event.get('severity', 'NONE')}, status: {event.get('status')})."
        )
        return AIResponse(
            text=text,
            provider=self.provider_name,
            model_name=self.model_name,
            is_external=False,
        )

    def summarize_session(self, session_facts: dict[str, Any]) -> AIResponse:
        text = (
            f"Session '{session_facts.get('session_name', 'Unknown')}' "
            f"({session_facts.get('input_mode', 'synthetic')} mode): "
            f"{session_facts.get('total_frames', 0)} frames processed, "
            f"{session_facts.get('people_observed', 0)} unique people and "
            f"{session_facts.get('vehicles_observed', 0)} unique vehicles observed, "
            f"{session_facts.get('total_events', 0)} consolidated events, and "
            f"{session_facts.get('total_alerts', 0)} security alerts "
            f"({session_facts.get('critical_alerts', 0)} critical). "
            f"Locations covered: {', '.join(session_facts.get('locations', [])) or 'None'}."
        )
        return AIResponse(
            text=text,
            provider=self.provider_name,
            model_name=self.model_name,
            is_external=False,
        )
