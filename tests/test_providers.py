from __future__ import annotations

from unittest.mock import MagicMock, patch

from providers.base import AIResponse
from providers.builtin import BuiltinPythonProvider
from providers.factory import create_provider


def test_builtin_provider_default_works_without_keys():
    p = create_provider("builtin")
    assert isinstance(p, BuiltinPythonProvider)
    status = p.test_connection()
    assert status.connected is True
    assert status.status_label == "Active (Built-in)"
    resp = p.describe_frame({"location": "Main Gate", "detections": [], "input_source": "synthetic"})
    assert not resp.is_external
    assert "Main Gate" in resp.text


def test_external_providers_missing_api_key():
    for name in ("gemini", "openai", "anthropic"):
        with patch("providers.factory.get_env_api_key", return_value=None):
            prov = create_provider(name, api_key=None)
            status = prov.validate_config()
            assert status.connected is False
            assert status.status_label == "Missing Key"


def test_gemini_invalid_key_and_timeout_mocked():
    prov = create_provider("gemini", api_key="bad-key")
    with patch.object(prov, "_build_client") as mock_client:
        mock_client.return_value.models.generate_content.side_effect = RuntimeError("401 Invalid API key")
        status = prov.test_connection()
        assert status.connected is False
        assert status.status_label == "Invalid Key"

    with patch.object(prov, "_build_client") as mock_client:
        mock_client.return_value.models.generate_content.side_effect = TimeoutError("Request timed out")
        status = prov.test_connection()
        assert status.connected is False
        assert status.status_label == "Timeout"


def test_openai_provider_switch_mocked_success():
    prov = create_provider("openai", api_key="sk-test", model_name="gpt-4o-mini")
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content="OK"))]
    with patch.object(prov, "_build_client") as mock_client:
        mock_client.return_value.chat.completions.create.return_value = mock_resp
        status = prov.test_connection()
        assert status.connected is True
        assert status.status_label == "Connected"
        assert status.model_name == "gpt-4o-mini"


def test_provider_call_limit_enforced():
    prov = create_provider("openai", api_key="sk-test")
    prov.guardrails.max_calls_per_session = 1
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock(message=MagicMock(content="One person at gate."))]
    with patch.object(prov, "_build_client") as mock_client:
        mock_client.return_value.chat.completions.create.return_value = mock_resp
        r1 = prov.describe_frame({"location": "Main Gate", "detections": []})
        r2 = prov.describe_frame({"location": "Main Gate", "detections": []})
    assert r1.success is True
    assert r2.success is False
    assert "limit" in (r2.error or "").lower()
