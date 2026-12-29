"""Configuration loading utilities for HomeMind YAML configs and .env settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


@dataclass
class AppSettings:
    llm_provider: str = "offline"
    google_api_key: str = ""
    openai_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    openai_model: str = "gpt-4o-mini"
    seed: int = 42
    flagship_pack: str = "finance"
    log_level: str = "INFO"
    llm_timeout: int = 15
    llm_max_retries: int = 2


def load_settings(env_path: Path | None = None) -> AppSettings:
    """Load runtime settings from .env and environment variables."""
    dotenv_target = env_path or (PROJECT_ROOT / ".env")
    if dotenv_target.exists():
        load_dotenv(dotenv_path=dotenv_target, override=False)

    provider = os.getenv("HOMEMIND_LLM_PROVIDER", "offline").strip().lower()
    if provider not in {"offline", "gemini", "openai"}:
        provider = "offline"

    return AppSettings(
        llm_provider=provider,
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        gemini_model=os.getenv("HOMEMIND_GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        openai_model=os.getenv("HOMEMIND_OPENAI_MODEL", "gpt-4o-mini").strip(),
        seed=int(os.getenv("HOMEMIND_SEED", "42")),
        flagship_pack=os.getenv("HOMEMIND_FLAGSHIP_PACK", "finance").strip().lower(),
        log_level=os.getenv("HOMEMIND_LOG_LEVEL", "INFO").strip().upper(),
        llm_timeout=int(os.getenv("HOMEMIND_LLM_TIMEOUT", "15")),
        llm_max_retries=int(os.getenv("HOMEMIND_LLM_MAX_RETRIES", "2")),
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file {path}")
    return data


def load_house_layout(path: Path | None = None) -> dict[str, Any]:
    return _load_yaml(path or (CONFIGS_DIR / "house_layout.yaml"))


def load_devices_config(path: Path | None = None) -> dict[str, Any]:
    return _load_yaml(path or (CONFIGS_DIR / "devices.yaml"))


def load_tariff_config(path: Path | None = None) -> dict[str, Any]:
    return _load_yaml(path or (CONFIGS_DIR / "tariff.yaml"))


def load_routines_config(path: Path | None = None) -> dict[str, Any]:
    return _load_yaml(path or (CONFIGS_DIR / "routines.yaml"))


def load_all_configs(configs_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    base = configs_dir or CONFIGS_DIR
    return {
        "house_layout": load_house_layout(base / "house_layout.yaml"),
        "devices": load_devices_config(base / "devices.yaml"),
        "tariff": load_tariff_config(base / "tariff.yaml"),
        "routines": load_routines_config(base / "routines.yaml"),
    }
