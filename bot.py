"""Submission entry points.

- `compose(category, merchant, trigger, customer)` — the function from challenge-brief §7.1.
- `app` — the HTTP server from challenge-testing-brief §2 (`uvicorn bot:app`).
"""

from __future__ import annotations

import asyncio
from typing import Any

from vera.app import app  # noqa: F401  (re-exported for `uvicorn bot:app`)
from vera.composer import Composer
from vera.config import settings
from vera.llm import GeminiClient
from vera.prompts import make_rewriter

_resolved_model: str | None = None


async def compose_async(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    composer: Composer | None = None,
) -> dict[str, Any]:
    global _resolved_model
    client = None
    if composer is None:
        composer = Composer(timeout_s=settings.llm_timeout_s)
        if settings.use_llm and settings.llm_api_key:
            client = GeminiClient(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model=_resolved_model or settings.llm_model,
                rpm=settings.llm_rpm,
                timeout_s=settings.llm_timeout_s,
                reasoning_effort=settings.llm_reasoning_effort,
            )
            composer.rewriter = make_rewriter(client)
    try:
        draft = await composer.compose(category, merchant, trigger, customer, timeout_s=30)
    finally:
        if client is not None:
            _resolved_model = client.model
            await client.aclose()
    return {
        "body": draft.body,
        "cta": draft.cta,
        "send_as": draft.send_as,
        "suppression_key": draft.suppression_key,
        "rationale": draft.rationale,
    }


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic for the same inputs; completes well under 30s."""
    return asyncio.run(compose_async(category, merchant, trigger, customer))


if __name__ == "__main__":
    # `python bot.py` — reads PORT itself, so no shell is needed to expand it (Railway/Render/Docker).
    import os

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT") or 8080), workers=1)
