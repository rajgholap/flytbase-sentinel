from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RULES_YAML_PATH = PROJECT_ROOT / "config" / "security_rules.yaml"


def _secrets_file_exists() -> bool:
    candidates = [
        Path.home() / ".streamlit" / "secrets.toml",
        PROJECT_ROOT / ".streamlit" / "secrets.toml",
        Path.cwd() / ".streamlit" / "secrets.toml",
    ]
    return any(p.is_file() for p in candidates)


def _read_secret(name: str, default: str | None = None) -> str | None:
    """Read credential/config from environment first, then Streamlit secrets if a secrets file exists."""
    val = os.getenv(name)
    if val is not None and str(val).strip() != "":
        return str(val).strip()
    if _secrets_file_exists():
        try:
            import streamlit as st

            if hasattr(st, "secrets") and name in st.secrets:
                secret_val = st.secrets[name]
                if secret_val is not None and str(secret_val).strip() != "":
                    return str(secret_val).strip()
        except Exception:
            pass
    return default


class ZoneConfig(BaseModel):
    name: str
    restricted: bool = False
    lat_range: tuple[float, float]
    lon_range: tuple[float, float]
    color: str = "#38BDF8"
    rect: tuple[float, float, float, float] = (0.1, 0.1, 0.3, 0.3)


class PropertyConfig(BaseModel):
    name: str = "Sentinel Compound"
    center_lat: float = 18.5204
    center_lon: float = 73.8567
    altitude_min_m: float = 5.0
    altitude_max_m: float = 120.0
    max_lat_delta: float = 0.02
    max_lon_delta: float = 0.02


class TrackingConfig(BaseModel):
    max_gap_seconds: float = 12.0
    min_confidence: float = 0.35
    exit_timeout_seconds: float = 15.0


class AfterHoursConfig(BaseModel):
    start_hour: int = 22
    end_hour: int = 6


class RuleConfig(BaseModel):
    enabled: bool = True
    object_types: list[str] = Field(default_factory=list)
    zones: list[str] = Field(default_factory=list)
    duration_threshold_seconds: float = 0.0
    min_entries: int = 2
    start_hour: int | None = None
    end_hour: int | None = None
    keywords: list[str] = Field(default_factory=list)
    severity: Literal["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"] = "MEDIUM"
    cooldown_seconds: float = 60.0
    description: str = ""


class SecurityRulesConfig(BaseModel):
    property: PropertyConfig = Field(default_factory=PropertyConfig)
    zones: list[ZoneConfig] = Field(default_factory=list)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    after_hours: AfterHoursConfig = Field(default_factory=AfterHoursConfig)
    rules: dict[str, RuleConfig] = Field(default_factory=dict)

    def get_zone(self, name: str) -> ZoneConfig | None:
        for zone in self.zones:
            if zone.name.lower() == name.lower():
                return zone
        return None


class VisionSettings(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str = "yolo11n.pt"
    confidence_threshold: float = 0.35
    sample_fps: float = 1.0
    max_upload_mb: int = 50
    max_video_duration_seconds: int = 120
    max_extracted_frames: int = 120
    target_classes: list[str] = Field(
        default_factory=lambda: [
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "bus",
            "truck",
        ]
    )


class ExternalAIGuardrails(BaseModel):
    frame_sample_interval: int = 5
    max_image_dim: int = 768
    max_frames_per_request: int = 4
    request_timeout_seconds: float = 15.0
    max_retries: int = 1
    max_output_tokens: int = 512
    max_calls_per_session: int = 20


class AppSettings(BaseModel):
    app_name: str = "FlytBase Sentinel"
    app_subtitle: str = "Agentic Drone Security Analyst"
    database_provider: str = "sqlite"
    database_url: str | None = None
    sqlite_path: Path = PROJECT_ROOT / "data" / "sentinel.db"
    supabase_url: str | None = None
    supabase_key: str | None = None
    supabase_bucket: str = "sentinel-media"
    vision: VisionSettings = Field(default_factory=VisionSettings)
    ai_guardrails: ExternalAIGuardrails = Field(default_factory=ExternalAIGuardrails)
    rules_path: Path = RULES_YAML_PATH


PROVIDER_MODEL_OPTIONS: dict[str, list[str]] = {
    "builtin": ["deterministic-python-v1"],
    "gemini": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
    "openai": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
    "anthropic": ["claude-3-5-haiku-latest", "claude-3-7-sonnet-latest"],
}

PROVIDER_ENV_KEYS: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def get_env_api_key(provider: str) -> str | None:
    env_name = PROVIDER_ENV_KEYS.get(provider.lower())
    if not env_name:
        return None
    return _read_secret(env_name)


def load_settings() -> AppSettings:
    db_url = _read_secret("DATABASE_URL")
    db_provider = (_read_secret("DATABASE_PROVIDER") or ("neon" if db_url else "sqlite")).lower()
    if db_provider == "neon" and not db_url:
        db_provider = "sqlite"

    sqlite_override = _read_secret("SQLITE_PATH")
    sqlite_path = Path(sqlite_override) if sqlite_override else PROJECT_ROOT / "data" / "sentinel.db"

    return AppSettings(
        database_provider=db_provider,
        database_url=db_url,
        sqlite_path=sqlite_path,
        supabase_url=_read_secret("SUPABASE_URL"),
        supabase_key=_read_secret("SUPABASE_KEY"),
        supabase_bucket=_read_secret("SUPABASE_BUCKET", "sentinel-media") or "sentinel-media",
    )


@lru_cache(maxsize=1)
def load_security_rules(path: str | None = None) -> SecurityRulesConfig:
    target = Path(path) if path else RULES_YAML_PATH
    with target.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}
    return SecurityRulesConfig.model_validate(raw)


def clear_rules_cache() -> None:
    load_security_rules.cache_clear()
