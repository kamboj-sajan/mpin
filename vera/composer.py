"""Turns (category, merchant, trigger, customer) into a sendable Draft.

The deterministic template always runs first. When an LLM is configured it may rewrite
the body, but the result must pass validation or the template is kept. Results are
cached by the exact context versions so the same inputs always yield the same message.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from . import templates
from .facts import Facts, parse_now
from .templates import Draft
from .validate import check, known_numbers, lost_numbers

log = logging.getLogger("vera.composer")

# An LLM rewriter: (draft, facts) -> improved Draft or None.
Rewriter = Callable[[Draft, Facts], Awaitable[Draft | None]]


class Composer:
    def __init__(self, rewriter: Rewriter | None = None, timeout_s: float = 8.0) -> None:
        self.rewriter = rewriter
        self.timeout_s = timeout_s
        self._cache: dict[tuple, Draft] = {}
        self._inflight: dict[tuple, asyncio.Task] = {}

    def clear(self) -> None:
        self._cache.clear()
        for task in self._inflight.values():
            task.cancel()
        self._inflight.clear()

    def template_only(self, category, merchant, trigger, customer=None, now=None) -> Draft:
        return templates.build(category, merchant, trigger, customer, now)

    async def compose(
        self,
        category: dict[str, Any],
        merchant: dict[str, Any],
        trigger: dict[str, Any],
        customer: dict[str, Any] | None = None,
        now: str | None = None,
        *,
        cache_key: tuple | None = None,
        timeout_s: float | None = None,
    ) -> Draft:
        if cache_key is not None and cache_key in self._cache:
            return self._cache[cache_key]
        if cache_key is not None and cache_key in self._inflight:
            try:
                return await asyncio.shield(self._inflight[cache_key])
            except Exception:  # noqa: BLE001 - fall through to a fresh compose
                pass
        task = asyncio.ensure_future(self._compose(category, merchant, trigger, customer, now, timeout_s or self.timeout_s))
        if cache_key is not None:
            self._inflight[cache_key] = task
        try:
            draft = await task
        finally:
            if cache_key is not None:
                self._inflight.pop(cache_key, None)
        if cache_key is not None:
            self._cache[cache_key] = draft
        return draft

    async def _compose(self, category, merchant, trigger, customer, now, timeout_s: float) -> Draft:
        draft = templates.build(category, merchant, trigger, customer, now)
        if self.rewriter is None:
            return draft
        facts = Facts(category=category or {}, merchant=merchant or {}, trigger=trigger, customer=customer, now=parse_now(now))
        try:
            improved = await asyncio.wait_for(self.rewriter(draft, facts), timeout=timeout_s)
        except Exception as exc:  # noqa: BLE001 - any LLM failure keeps the template
            log.warning("LLM rewrite failed for %s: %r", draft.trigger_id, exc)
            return draft
        if improved is None:
            return draft
        allowed = known_numbers(category, merchant, trigger, customer, facts.sheet(), draft.body)
        issues = check(improved.body, category, allowed_numbers=allowed, slot_flow=bool(draft.plan.slots))
        dropped = lost_numbers(draft.body, improved.body)
        if dropped:
            issues.append(f"dropped figures from the draft: {', '.join(dropped)}")
        if issues:
            log.info("LLM draft rejected for %s: %s", draft.trigger_id, issues)
            return draft
        return improved
