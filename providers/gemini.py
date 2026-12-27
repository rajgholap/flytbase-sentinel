from __future__ import annotations

import logging
from typing import Any, Optional

from config.settings import ExternalAIGuardrails
from providers.base import AIResponse, BaseAIProvider, ProviderStatus
from vision.video_processor import jpeg_bytes_to_pil_bytes

logger = logging.getLogger(__name__)


class GeminiProvider(BaseAIProvider):
    """Optional Google Gemini provider using the current google-genai SDK."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        guardrails: Optional[ExternalAIGuardrails] = None,
    ) -> None:
        super().__init__(model_name=model_name, api_key=api_key, guardrails=guardrails)

    @property
    def provider_name(self) -> str:
        return "gemini"

    def _build_client(self) -> Any:
        from google import genai
        from google.genai import types

        timeout_ms = int(self.guardrails.request_timeout_seconds * 1000)
        return genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def validate_config(self) -> ProviderStatus:
        if not self._api_key or not self._api_key.strip():
            return ProviderStatus(
                provider=self.provider_name,
                model_name=self.model_name,
                connected=False,
                status_label="Missing Key",
                message="GEMINI_API_KEY is not configured. Provide a key or use Built-in Python.",
            )
        try:
            import google.genai  # noqa: F401
        except ImportError:
            return ProviderStatus(
                provider=self.provider_name,
                model_name=self.model_name,
                connected=False,
                status_label="Package Missing",
                message="Package 'google-genai' is not installed.",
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
            resp = client.models.generate_content(
                model=self.model_name,
                contents="Reply with exactly: OK",
            )
            if getattr(resp, "text", None):
                return ProviderStatus(
                    provider=self.provider_name,
                    model_name=self.model_name,
                    connected=True,
                    status_label="Connected",
                    message=f"Gemini ({self.model_name}) validated and active.",
                )
            return ProviderStatus(
                provider=self.provider_name,
                model_name=self.model_name,
                connected=False,
                status_label="Error",
                message="Gemini returned an empty response.",
            )
        except Exception as exc:
            return self._classify_error(exc)

    def _classify_error(self, exc: Exception) -> ProviderStatus:
        msg = f"{type(exc).__name__}: {exc}"
        low = msg.lower()
        if "timeout" in low or "timed out" in low:
            label = "Timeout"
        elif "api key" in low or "unauthenticated" in low or "401" in low or "403" in low or "invalid" in low:
            label = "Invalid Key"
        else:
            label = "Error"
        return ProviderStatus(
            provider=self.provider_name,
            model_name=self.model_name,
            connected=False,
            status_label=label,  # type: ignore[arg-type]
            message=f"Gemini connection failed ({label}). Falling back is available.",
        )

    def describe_frame(
        self,
        context: dict[str, Any],
        image_bytes: Optional[bytes] = None,
    ) -> AIResponse:
        if not self.can_make_call():
            return AIResponse(
                text="",
                provider=self.provider_name,
                model_name=self.model_name,
                is_external=True,
                success=False,
                error="Session external AI call limit reached.",
            )
        try:
            from google.genai import types

            client = self._build_client()
            prompt = (
                "You are a concise drone security analyst. Describe only what is visibly "
                "supported in the scene or telemetry. Do NOT invent identities or vehicle models. "
                f"Zone: {context.get('location')}. Source: {context.get('input_source')}. "
                f"Detections: {context.get('detections')}. "
                "Provide 1-2 factual sentences."
            )
            contents: list[Any] = [prompt]
            if image_bytes:
                safe_bytes = jpeg_bytes_to_pil_bytes(
                    image_bytes, max_dim=self.guardrails.max_image_dim
                )
                contents.append(types.Part.from_bytes(data=safe_bytes, mime_type="image/jpeg"))

            self._record_call()
            resp = client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    max_output_tokens=self.guardrails.max_output_tokens
                ),
            )
            return AIResponse(
                text=(getattr(resp, "text", "") or "").strip(),
                provider=self.provider_name,
                model_name=self.model_name,
                is_external=True,
                success=True,
            )
        except Exception as exc:
            logger.warning("Gemini describe_frame error: %s", type(exc).__name__)
            return AIResponse(
                text="",
                provider=self.provider_name,
                model_name=self.model_name,
                is_external=True,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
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
            from google.genai import types

            client = self._build_client()
            contents: list[Any] = [
                "Explain this security event clearly in 2-3 sentences based strictly on facts. "
                "Do not alter severity or invent unseen actions.\n"
                f"Event: {event}"
            ]
            for raw in (sample_frames or [])[: self.guardrails.max_frames_per_request]:
                safe = jpeg_bytes_to_pil_bytes(raw, max_dim=self.guardrails.max_image_dim)
                contents.append(types.Part.from_bytes(data=safe, mime_type="image/jpeg"))
            self._record_call()
            resp = client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    max_output_tokens=self.guardrails.max_output_tokens
                ),
            )
            return AIResponse(
                text=(getattr(resp, "text", "") or "").strip(),
                provider=self.provider_name,
                model_name=self.model_name,
                is_external=True,
                success=True,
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
            from google.genai import types

            client = self._build_client()
            self._record_call()
            resp = client.models.generate_content(
                model=self.model_name,
                contents=(
                    "Summarize this drone security monitoring session strictly from the JSON facts below. "
                    "Do not fabricate events, identities, or counts.\n"
                    f"{session_facts}"
                ),
                config=types.GenerateContentConfig(
                    max_output_tokens=self.guardrails.max_output_tokens
                ),
            )
            return AIResponse(
                text=(getattr(resp, "text", "") or "").strip(),
                provider=self.provider_name,
                model_name=self.model_name,
                is_external=True,
                success=True,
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
                is_external=False, success=True, error="External limit reached; returned deterministic answer."
            )
        try:
            from google.genai import types

            client = self._build_client()
            self._record_call()
            resp = client.models.generate_content(
                model=self.model_name,
                contents=(
                    "Answer the operator's question concisely using ONLY the retrieved database evidence below. "
                    "If the evidence does not contain the answer, say so explicitly.\n"
                    f"Question: {question}\nEvidence:\n{evidence_text}"
                ),
                config=types.GenerateContentConfig(
                    max_output_tokens=self.guardrails.max_output_tokens
                ),
            )
            return AIResponse(
                text=(getattr(resp, "text", "") or evidence_text).strip(),
                provider=self.provider_name,
                model_name=self.model_name,
                is_external=True,
                success=True,
            )
        except Exception as exc:
            return AIResponse(
                text=evidence_text, provider=self.provider_name, model_name=self.model_name,
                is_external=True, success=False, error=f"{type(exc).__name__}: {exc}"
            )
