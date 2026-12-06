"""
ROSE Configuration Loader
Loads settings.yaml with environment variable overrides.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with env var support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # NVIDIA NIM
    nim_endpoint: str = "https://integrate.api.nvidia.com/v1"
    nim_model: str = "nvidia/nemotron-3-ultra"
    nim_api_key: str | None = None
    nim_temperature: float = 0.7
    nim_max_tokens: int = 1024
    nim_top_p: float = 0.9

    # Voice (matches flattened YAML keys: voice.tts.*, voice.stt.*)
    voice_tts_voice: str = "en-US-AriaNeural"
    voice_tts_rate: str = "+0%"
    voice_tts_volume: str = "+0%"
    voice_tts_pitch: str = "+0Hz"

    voice_stt_model_size: str = "base"
    voice_stt_device: str = "auto"
    voice_stt_compute_type: str = "auto"
    voice_stt_language: str = "en"
    voice_stt_vad_filter: bool = False
    voice_stt_silence_threshold: float = 0.0005

    # Memory
    memory_path: str = "memory/memory.json"

    # Personality
    personality_config: str = "config/personality.yaml"

    # Debug
    debug: bool = False


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load YAML config file."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_configs(base: dict, override: dict) -> dict:
    """Deep merge two config dicts."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result


def _flatten_dict(d: dict, parent_key: str = "", sep: str = "_") -> dict:
    """Recursively flatten nested dict for pydantic-settings."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def get_settings() -> Settings:
    """Get settings with YAML config as base, env vars as override."""
    # Load YAML config first
    yaml_config = load_yaml_config("config/settings.yaml")

    # Convert nested YAML to flat env-style for pydantic-settings (recursive)
    flat_config = _flatten_dict(yaml_config)

    # Create settings - env vars take precedence over YAML
    return Settings(**flat_config)


# ──────────────────────────────────────────────────────────────
# Singleton
# ──────────────────────────────────────────────────────────────

_settings: Settings | None = None


def get_config() -> Settings:
    """Get singleton settings instance."""
    global _settings
    if _settings is None:
        _settings = get_settings()
    return _settings