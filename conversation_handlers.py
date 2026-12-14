"""Optional multi-turn handler from challenge-brief §7.4.

`state` is a plain dict:
    {
      "conversation_id": "conv_...",
      "category": {...}, "merchant": {...}, "trigger": {...}, "customer": {...} | None,
      "turns": [{"from": "vera" | "merchant" | "customer", "body": "..."}, ...]
    }
The opening message is rebuilt from the trigger so the reply knows what was offered.
"""

from __future__ import annotations

import asyncio
from typing import Any

from vera import templates
from vera.conversations import Conversation, ConversationBook
from vera.facts import Facts
from vera.language import EN, HI_EN
from vera.replies import ReplyEngine
from vera.store import ContextStore


def respond(state: dict[str, Any], merchant_message: str) -> dict[str, Any]:
    return asyncio.run(respond_async(state, merchant_message))


async def respond_async(state: dict[str, Any], merchant_message: str) -> dict[str, Any]:
    category, merchant = state.get("category") or {}, state.get("merchant") or {}
    trigger, customer = state.get("trigger") or {}, state.get("customer")

    store = ContextStore()
    store.put("category", merchant.get("category_slug", ""), 1, category)
    store.put("merchant", merchant.get("merchant_id", ""), 1, merchant)
    if trigger.get("id"):
        store.put("trigger", trigger["id"], 1, trigger)
    if customer:
        store.put("customer", customer.get("customer_id", ""), 1, customer)

    book = ConversationBook()
    conv_id = state.get("conversation_id") or f"conv_{trigger.get('id', 'adhoc')}"
    if trigger:
        draft = templates.build(category, merchant, trigger, customer)
        f = Facts(category=category, merchant=merchant, trigger=trigger, customer=customer)
        code_mix = f.cust_code_mix if draft.send_as == "merchant_on_behalf" else f.code_mix
        conv = Conversation(
            conversation_id=conv_id, merchant_id=draft.merchant_id, customer_id=draft.customer_id,
            trigger_id=draft.trigger_id, kind=draft.kind, send_as=draft.send_as,
            language=HI_EN if code_mix else EN, plan=draft.plan,
        )
        book.start(conv)
    else:
        conv = book.get_or_stub(conv_id, merchant.get("merchant_id"), (customer or {}).get("customer_id"))

    sender = conv.customer_id or conv.merchant_id or conv_id
    for turn in state.get("turns", []):
        if turn.get("from") == "vera":
            conv.add_bot(turn.get("body", ""))
        else:
            conv.add_inbound(turn.get("from", "merchant"), turn.get("body", ""))
            book.note_inbound(sender, turn.get("body", ""))

    engine = ReplyEngine(store, book)
    return await engine.handle(
        conv_id,
        merchant_message,
        merchant_id=conv.merchant_id,
        customer_id=conv.customer_id,
        from_role="customer" if conv.customer_id else "merchant",
    )
