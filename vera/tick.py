"""Handles /v1/tick: decide which active triggers are worth a message right now."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .composer import Composer
from .conversations import Conversation, ConversationBook
from .facts import Facts
from .language import HI_EN, EN
from .store import ContextStore

log = logging.getLogger("vera.tick")

MAX_ACTIONS = 20


class TickEngine:
    def __init__(self, store: ContextStore, book: ConversationBook, composer: Composer, budget_s: float = 9.0) -> None:
        self.store = store
        self.book = book
        self.composer = composer
        self.budget_s = budget_s

    def cache_key(self, trigger_id: str) -> tuple | None:
        trigger = self.store.get("trigger", trigger_id)
        if not trigger:
            return None
        merchant_id = trigger.get("merchant_id")
        merchant = self.store.get("merchant", merchant_id) or {}
        return (
            trigger_id,
            self.store.version("trigger", trigger_id),
            merchant_id,
            self.store.version("merchant", merchant_id),
            merchant.get("category_slug"),
            self.store.version("category", merchant.get("category_slug")),
            trigger.get("customer_id"),
            self.store.version("customer", trigger.get("customer_id")),
        )

    def contexts(self, trigger_id: str) -> dict[str, Any] | None:
        trigger = self.store.get("trigger", trigger_id)
        if not trigger:
            return None
        merchant = self.store.get("merchant", trigger.get("merchant_id"))
        if not merchant:
            return None
        category = self.store.get("category", merchant.get("category_slug"))
        if not category:
            return None
        customer = self.store.get("customer", trigger.get("customer_id")) if trigger.get("customer_id") else None
        return {"trigger": trigger, "merchant": merchant, "category": category, "customer": customer}

    def eligible(self, trigger_id: str, ctx: dict[str, Any]) -> tuple[bool, str]:
        trigger, merchant, customer = ctx["trigger"], ctx["merchant"], ctx["customer"]
        if trigger_id in self.book.sent_triggers:
            return False, "already sent"
        key = trigger.get("suppression_key")
        if key and key in self.book.sent_suppression_keys:
            return False, "suppressed"
        if merchant.get("merchant_id") in self.book.opted_out:
            return False, "merchant opted out"
        if trigger.get("scope") == "customer" or trigger.get("customer_id"):
            if not customer:
                return False, "customer context not loaded yet"
            if customer.get("customer_id") in self.book.opted_out:
                return False, "customer opted out"
            ok, why = Facts(category=ctx["category"], merchant=merchant, trigger=trigger, customer=customer).can_message_customer()
            if not ok:
                return False, why
        return True, ""

    async def prefetch(self, trigger_id: str) -> None:
        """Compose as soon as a trigger arrives so /v1/tick only has to look it up."""
        ctx = self.contexts(trigger_id)
        if not ctx or not self.eligible(trigger_id, ctx)[0]:
            return
        try:
            await self.composer.compose(
                ctx["category"], ctx["merchant"], ctx["trigger"], ctx["customer"], None,
                cache_key=self.cache_key(trigger_id), timeout_s=120,
            )
        except Exception as exc:  # noqa: BLE001 - prefetch is best-effort
            log.warning("prefetch failed for %s: %s", trigger_id, exc)

    async def run(self, now: str | None, available: list[str]) -> list[dict[str, Any]]:
        candidates = []
        seen = set()
        for tid in available:
            if tid in seen:
                continue
            seen.add(tid)
            ctx = self.contexts(tid)
            if not ctx:
                continue
            ok, why = self.eligible(tid, ctx)
            if not ok:
                log.debug("skip %s: %s", tid, why)
                continue
            candidates.append((tid, ctx))

        # Most urgent first; one message per recipient per tick.
        candidates.sort(key=lambda c: -int(c[1]["trigger"].get("urgency") or 0))
        chosen, recipients = [], set()
        for tid, ctx in candidates:
            recipient = ctx["trigger"].get("customer_id") or ctx["trigger"].get("merchant_id")
            if recipient in recipients:
                continue
            recipients.add(recipient)
            chosen.append((tid, ctx))
            if len(chosen) >= MAX_ACTIONS:
                break

        async def one(tid: str, ctx: dict[str, Any]):
            return await self.composer.compose(
                ctx["category"], ctx["merchant"], ctx["trigger"], ctx["customer"], now, cache_key=self.cache_key(tid)
            )

        tasks = [asyncio.ensure_future(one(tid, ctx)) for tid, ctx in chosen]
        done = []
        if tasks:
            finished, pending = await asyncio.wait(tasks, timeout=self.budget_s)
            for task in pending:
                task.cancel()
        for (tid, ctx), task in zip(chosen, tasks):
            if task.done() and not task.cancelled() and task.exception() is None:
                draft = task.result()
            else:  # over budget: the template is instant and always valid
                draft = self.composer.template_only(ctx["category"], ctx["merchant"], ctx["trigger"], ctx["customer"], now)
            done.append(self._register(draft, ctx))
        return done

    def _register(self, draft, ctx) -> dict[str, Any]:
        merchant = ctx["merchant"]
        langs = merchant.get("identity", {}).get("languages", [])
        if draft.send_as == "merchant_on_behalf":
            facts = Facts(category=ctx["category"], merchant=merchant, trigger=ctx["trigger"], customer=ctx["customer"])
            language = HI_EN if facts.cust_code_mix else EN
        else:
            language = HI_EN if "hi" in langs and Facts(ctx["category"], merchant, ctx["trigger"]).code_mix else EN
        conv = Conversation(
            conversation_id=draft.conversation_id,
            merchant_id=draft.merchant_id,
            customer_id=draft.customer_id,
            trigger_id=draft.trigger_id,
            kind=draft.kind,
            send_as=draft.send_as,
            language=language,
            plan=draft.plan,
        )
        conv.add_bot(draft.body, draft.cta)
        self.book.start(conv)
        self.book.sent_triggers.add(draft.trigger_id)
        if draft.suppression_key:
            self.book.sent_suppression_keys.add(draft.suppression_key)
        return draft.action()
