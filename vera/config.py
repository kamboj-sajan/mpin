"""Runtime settings, read once from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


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


@dataclass(frozen=True)
class Settings:
    # LLM
    model: str = field(default_factory=lambda: os.getenv("VERA_MODEL", "claude-opus-5-5"))
    effort: str = field(default_factory=lambda: os.getenv("VERA_EFFORT", "low"))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("VERA_LLM_TIMEOUT", 8.0))
    llm_concurrency: int = field(default_factory=lambda: int(_env_float("VERA_LLM_CONCURRENCY", 8)))
    use_fallbacks: bool = field(default_factory=lambda: _env_bool("VERA_LLM_FALLBACKS", True))
    # LLM is used only when explicitly enabled or when credentials are present.
    use_llm: bool = field(
        default_factory=lambda: _env_bool(
            "VERA_USE_LLM",
            bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")),
        )
    )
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
