"""Runtime settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _api_key() -> str:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("VERA_LLM_API_KEY") or ""


@dataclass(frozen=True)
class Settings:
    # LLM: Gemini free tier through its OpenAI-compatible endpoint.
    llm_api_key: str = field(default_factory=_api_key)
    llm_base_url: str = field(default_factory=lambda: os.getenv("VERA_LLM_BASE_URL", GEMINI_OPENAI_BASE))
    # "auto" picks the newest stable Flash-Lite model the key can see.
    llm_model: str = field(default_factory=lambda: os.getenv("VERA_LLM_MODEL", "auto"))
    llm_rpm: int = field(default_factory=lambda: int(_env_float("VERA_LLM_RPM", 14)))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("VERA_LLM_TIMEOUT", 8.0))
    llm_reasoning_effort: str = field(default_factory=lambda: os.getenv("VERA_LLM_REASONING_EFFORT", ""))
    use_llm: bool = field(default_factory=lambda: _env_bool("VERA_USE_LLM", bool(_api_key())))
    # Overall budget for /v1/tick and /v1/reply (the judge allows 10-30s).
    request_budget_s: float = field(default_factory=lambda: _env_float("VERA_REQUEST_BUDGET", 9.0))

    # Identity reported on /v1/metadata
    team_name: str = field(default_factory=lambda: os.getenv("VERA_TEAM_NAME", "mpin"))
    team_members: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            m.strip() for m in os.getenv("VERA_TEAM_MEMBERS", "").split(",") if m.strip()
        )
    )
    contact_email: str = field(default_factory=lambda: os.getenv("VERA_CONTACT_EMAIL", ""))
    submitted_at: str = field(default_factory=lambda: os.getenv("VERA_SUBMITTED_AT", ""))


settings = Settings()
