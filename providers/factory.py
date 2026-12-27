from __future__ import annotations

from typing import Optional

from config.settings import (
    PROVIDER_MODEL_OPTIONS,
    ExternalAIGuardrails,
    get_env_api_key,
)
from providers.anthropic import AnthropicProvider
from providers.base import BaseAIProvider
from providers.builtin import BuiltinPythonProvider
from providers.gemini import GeminiProvider
from providers.openai_provider import OpenAIProvider


def create_provider(
    provider_name: str = "builtin",
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    guardrails: Optional[ExternalAIGuardrails] = None,
) -> BaseAIProvider:
    key = (provider_name or "builtin").strip().lower()
    if key == "builtin":
        return BuiltinPythonProvider(model_name=model_name or PROVIDER_MODEL_OPTIONS["builtin"][0])

    resolved_key = api_key if (api_key and api_key.strip()) else get_env_api_key(key)
    default_models = PROVIDER_MODEL_OPTIONS.get(key, [""])
    chosen_model = model_name or default_models[0]

    if key == "gemini":
        return GeminiProvider(model_name=chosen_model, api_key=resolved_key, guardrails=guardrails)
    if key == "openai":
        return OpenAIProvider(model_name=chosen_model, api_key=resolved_key, guardrails=guardrails)
    if key == "anthropic":
        return AnthropicProvider(model_name=chosen_model, api_key=resolved_key, guardrails=guardrails)

    raise ValueError(f"Unsupported AI provider: '{provider_name}'.")
