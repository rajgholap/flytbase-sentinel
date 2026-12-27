from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from config.settings import ExternalAIGuardrails


class ProviderStatus(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    provider: str
    model_name: str
    connected: bool
    status_label: Literal[
        "Active (Built-in)",
        "Connected",
        "Missing Key",
        "Invalid Key",
        "Timeout",
        "Package Missing",
        "Error",
        "Disabled",
    ]
    message: str


class AIResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    text: str
    provider: str
    model_name: str
    is_external: bool
    success: bool = True
    error: Optional[str] = None
    tokens_used: Optional[int] = None


class QueryIntent(BaseModel):
    intent: str = "general"
    object_type: Optional[str] = None
    location: Optional[str] = None
    severity: Optional[str] = None
    after_midnight: bool = False
    tracking_id: Optional[str] = None
    raw_question: str = ""


class BaseAIProvider(ABC):
    """Abstract interface for built-in and optional external multimodal AI providers."""

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        guardrails: Optional[ExternalAIGuardrails] = None,
    ) -> None:
        self.model_name = model_name
        # Held in memory only — never logged or persisted to database
        self._api_key = api_key
        self.guardrails = guardrails or ExternalAIGuardrails()
        self.calls_made = 0

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    def is_external(self) -> bool:
        return self.provider_name != "builtin"

    def can_make_call(self) -> bool:
        if not self.is_external:
            return True
        return self.calls_made < self.guardrails.max_calls_per_session

    def _record_call(self) -> None:
        self.calls_made += 1

    @abstractmethod
    def validate_config(self) -> ProviderStatus: ...

    @abstractmethod
    def test_connection(self) -> ProviderStatus: ...

    @abstractmethod
    def describe_frame(
        self,
        context: dict[str, Any],
        image_bytes: Optional[bytes] = None,
    ) -> AIResponse: ...

    @abstractmethod
    def interpret_event(
        self,
        event: dict[str, Any],
        sample_frames: Optional[list[bytes]] = None,
    ) -> AIResponse: ...

    @abstractmethod
    def summarize_session(self, session_facts: dict[str, Any]) -> AIResponse: ...

    def answer_grounded_question(
        self,
        question: str,
        evidence_text: str,
    ) -> AIResponse:
        return AIResponse(
            text=evidence_text,
            provider=self.provider_name,
            model_name=self.model_name,
            is_external=False,
            success=True,
        )
