from __future__ import annotations

import base64
import logging
from typing import Any, Optional

from config.settings import ExternalAIGuardrails
from providers.base import AIResponse, BaseAIProvider, ProviderStatus
from vision.video_processor import jpeg_bytes_to_pil_bytes

logger = logging.getLogger(__name__)


class AnthropicProvider(BaseAIProvider):
    """Optional Anthropic Claude provider supporting multimodal image input."""

    def __init__(
        self,
        model_name: str = "claude-3-5-haiku-latest",
        api_key: Optional[str] = None,
        guardrails: Optional[ExternalAIGuardrails] = None,
    ) -> None:
        super().__init__(model_name=model_name, api_key=api_key, guardrails=guardrails)

    @property
    def provider_name(self) -> str:
        return "anthropic"

    def _build_client(self) -> Any:
        import anthropic

        return anthropic.Anthropic(
            api_key=self._api_key,
            timeout=self.guardrails.request_timeout_seconds,
            max_retries=self.guardrails.max_retries,
        )

    def validate_config(self) -> ProviderStatus:
        if not self._api_key or not self._api_key.strip():
            return ProviderStatus(
                provider=self.provider_name,
                model_name=self.model_name,
                connected=False,
                status_label="Missing Key",
                message="ANTHROPIC_API_KEY is not configured. Provide a key or use Built-in Python.",
            )
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return ProviderStatus(
                provider=self.provider_name,
                model_name=self.model_name,
                connected=False,
                status_label="Package Missing",
                message="Package 'anthropic' is not installed. Run pip install anthropic.",
            )
        return ProviderStatus(
            provider=self.provider_name,
            model_name=self.model_name,
            connected=False,
            status_label="Disabled",
            message="API key present. Click 'Test Connection' to validate and activate.",
        )

    def test_connection(self) -> ProviderStatus:
        cfg_status = self.validate_config()
        if cfg_status.status_label in ("Missing Key", "Package Missing"):
            return cfg_status
        try:
            client = self._build_client()
            resp = client.messages.create(
                model=self.model_name,
                max_tokens=16,
                messages=[{"role": "user", "content": "Reply with OK"}],
            )
            if resp.content:
                return ProviderStatus(
                    provider=self.provider_name,
                    model_name=self.model_name,
                    connected=True,
                    status_label="Connected",
                    message=f"Anthropic ({self.model_name}) validated and active.",
                )
            return ProviderStatus(
                provider=self.provider_name, model_name=self.model_name,
                connected=False, status_label="Error", message="Anthropic returned empty content."
            )
        except Exception as exc:
            low = str(exc).lower()
            if "timeout" in low:
                label = "Timeout"
            elif "401" in low or "auth" in low or "api key" in low:
                label = "Invalid Key"
            else:
                label = "Error"
            return ProviderStatus(
                provider=self.provider_name,
                model_name=self.model_name,
                connected=False,
                status_label=label,  # type: ignore[arg-type]
                message=f"Anthropic connection failed ({label}).",
            )

    def describe_frame(
        self,
        context: dict[str, Any],
        image_bytes: Optional[bytes] = None,
    ) -> AIResponse:
        if not self.can_make_call():
            return AIResponse(
                text="", provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=False, error="Session external AI call limit reached."
            )
        try:
            client = self._build_client()
            content: list[dict[str, Any]] = []
            if image_bytes:
                safe = jpeg_bytes_to_pil_bytes(image_bytes, max_dim=self.guardrails.max_image_dim)
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(safe).decode("utf-8"),
                        },
                    }
                )
            content.append(
                {
                    "type": "text",
                    "text": (
                        "Describe only factual observations in 1-2 sentences. "
                        f"Zone: {context.get('location')}. Source: {context.get('input_source')}. "
                        f"Detections: {context.get('detections')}."
                    ),
                }
            )
            self._record_call()
            resp = client.messages.create(
                model=self.model_name,
                max_tokens=self.guardrails.max_output_tokens,
                messages=[{"role": "user", "content": content}],
            )
            text = "".join(getattr(b, "text", "") for b in resp.content).strip()
            return AIResponse(
                text=text, provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=True,
            )
        except Exception as exc:
            logger.warning("Anthropic describe_frame error: %s", type(exc).__name__)
            return AIResponse(
                text="", provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=False, error=f"{type(exc).__name__}: {exc}"
            )

    def interpret_event(
        self,
        event: dict[str, Any],
        sample_frames: Optional[list[bytes]] = None,
    ) -> AIResponse:
        if not self.can_make_call():
            return AIResponse(
                text="", provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=False, error="Session external AI call limit reached."
            )
        try:
            client = self._build_client()
            content: list[dict[str, Any]] = []
            for raw in (sample_frames or [])[: self.guardrails.max_frames_per_request]:
                safe = jpeg_bytes_to_pil_bytes(raw, max_dim=self.guardrails.max_image_dim)
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(safe).decode("utf-8"),
                        },
                    }
                )
            content.append(
                {"type": "text", "text": f"Explain this event concisely from facts only: {event}"}
            )
            self._record_call()
            resp = client.messages.create(
                model=self.model_name,
                max_tokens=self.guardrails.max_output_tokens,
                messages=[{"role": "user", "content": content}],
            )
            text = "".join(getattr(b, "text", "") for b in resp.content).strip()
            return AIResponse(
                text=text, provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=True,
            )
        except Exception as exc:
            return AIResponse(
                text="", provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=False, error=f"{type(exc).__name__}: {exc}"
            )

    def summarize_session(self, session_facts: dict[str, Any]) -> AIResponse:
        if not self.can_make_call():
            return AIResponse(
                text="", provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=False, error="Session external AI call limit reached."
            )
        try:
            client = self._build_client()
            self._record_call()
            resp = client.messages.create(
                model=self.model_name,
                max_tokens=self.guardrails.max_output_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": f"Summarize this monitoring session using ONLY these facts:\n{session_facts}",
                    }
                ],
            )
            text = "".join(getattr(b, "text", "") for b in resp.content).strip()
            return AIResponse(
                text=text, provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=True,
            )
        except Exception as exc:
            return AIResponse(
                text="", provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=False, error=f"{type(exc).__name__}: {exc}"
            )

    def answer_grounded_question(self, question: str, evidence_text: str) -> AIResponse:
        if not self.can_make_call():
            return AIResponse(
                text=evidence_text, provider="builtin", model_name="deterministic-python-v1",
                is_external=False, success=True,
            )
        try:
            client = self._build_client()
            self._record_call()
            resp = client.messages.create(
                model=self.model_name,
                max_tokens=self.guardrails.max_output_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Answer strictly from this database evidence; never fabricate.\n"
                            f"Question: {question}\nEvidence:\n{evidence_text}"
                        ),
                    }
                ],
            )
            text = "".join(getattr(b, "text", "") for b in resp.content).strip()
            return AIResponse(
                text=text or evidence_text, provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=True,
            )
        except Exception as exc:
            return AIResponse(
                text=evidence_text, provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=False, error=f"{type(exc).__name__}: {exc}"
            )
