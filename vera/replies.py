"""Handles /v1/reply: rules first, LLM only for genuinely open-ended replies."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from .classify import Classification, Intent, classify
from .conversations import Conversation, ConversationBook
from .language import EN, HI_EN, detect
from .plans import default_plan
from .store import ContextStore

# Signature of the optional LLM responder: returns a response dict or None to fall back.
LLMResponder = Callable[[Conversation, str, Classification, dict[str, Any]], Awaitable[dict[str, Any] | None]]

# Words that read as "still qualifying" right after a merchant has committed.
QUALIFYING_PHRASES = ("would you", "do you", "can you tell", "what if", "how about")


def send(body: str, cta: str, rationale: str) -> dict[str, Any]:
    return {"action": "send", "body": body, "cta": cta, "rationale": rationale}


def wait(seconds: int, rationale: str) -> dict[str, Any]:
    return {"action": "wait", "wait_seconds": int(seconds), "rationale": rationale}


def end(rationale: str) -> dict[str, Any]:
    return {"action": "end", "rationale": rationale}


def is_qualifying(body: str) -> bool:
    low = f" {body.lower()} "
    return any(p in low for p in QUALIFYING_PHRASES)


log = logging.getLogger("vera.replies")


class ReplyEngine:
    def __init__(
        self, store: ContextStore, book: ConversationBook, llm: LLMResponder | None = None, llm_timeout_s: float = 8.0
    ) -> None:
        self.store = store
        self.book = book
        self.llm = llm
        self.llm_timeout_s = llm_timeout_s

    async def _ask_llm(self, conv: Conversation, message: str, cls: Classification) -> dict[str, Any] | None:
        if self.llm is None:
            return None
        try:
            return await asyncio.wait_for(self.llm(conv, message, cls, self._contexts(conv)), timeout=self.llm_timeout_s)
        except Exception as exc:  # noqa: BLE001 - any failure falls back to rules/templates
            log.warning("LLM reply failed for %s: %s", conv.conversation_id, exc)
            return None

    # ------------------------------------------------------------------ entry point
    async def handle(
        self,
        conversation_id: str,
        message: str,
        *,
        merchant_id: str | None = None,
        customer_id: str | None = None,
        from_role: str = "merchant",
    ) -> dict[str, Any]:
        conv = self.book.get_or_stub(conversation_id, merchant_id, customer_id)
        if not conv.merchant_id and merchant_id:
            conv.merchant_id = merchant_id
        if conv.kind == "unknown" and conv.plan.deliverable == "" and not conv.turns:
            conv.plan = default_plan(self.store.get("merchant", conv.merchant_id))

        sender = customer_id or conv.customer_id or merchant_id or conv.merchant_id or conversation_id
        repeated = self.book.note_inbound(sender, message)
        cls = classify(message, repeated=repeated, slot_labels=conv.plan.slots if conv.customer_id else None)
        self._update_language(conv, message)
        conv.add_inbound(from_role, message)

        if cls.intent != Intent.AUTO_REPLY:
            self.book.auto_replies[sender] = 0

        if conv.status == "ended":
            if cls.intent in {Intent.OPT_OUT, Intent.HOSTILE, Intent.AUTO_REPLY, Intent.DECLINE, Intent.ACK}:
                return end("Conversation already closed; no further engagement on this thread.")
            conv.status = "open"  # merchant re-engaged on their own

        result = await self._dispatch(conv, message, cls, sender)
        return self._finalize(conv, result)

    # ------------------------------------------------------------------ routing
    async def _dispatch(self, conv: Conversation, message: str, cls: Classification, sender: str) -> dict[str, Any]:
        hi = conv.language == HI_EN
        customer_facing = conv.send_as == "merchant_on_behalf"

        if cls.intent == Intent.AUTO_REPLY:
            self.book.auto_replies[sender] += 1
            conv.auto_reply_count += 1
            n = self.book.auto_replies[sender]
            if n == 1:
                body = (
                    f"Lagta hai yeh auto-reply hai 🙂 Owner jab dekhein, bas YES reply kar dein — I'll {conv.plan.offer}."
                    if hi
                    else f"Looks like an auto-reply 🙂 When the owner sees this, just reply YES and I'll {conv.plan.offer}."
                )
                return send(body, "binary_yes_no", f"Auto-reply detected ({cls.reason}); one short flag for the owner.")
            if n == 2:
                conv.status = "waiting"
                return wait(86400, "Second auto-reply in a row: owner is not at the phone. Backing off 24h.")
            conv.status = "ended"
            return end(f"Auto-reply {n}x with no human reply; closing to avoid wasting turns.")

        if cls.intent == Intent.OPT_OUT:
            self.book.opted_out.add(sender)
            conv.status = "ended"
            return end("Merchant explicitly opted out; closing and suppressing future proactive sends.")

        if cls.intent == Intent.HOSTILE:
            self.book.opted_out.add(sender)
            if any("won't message again" in b or "message nahi karungi" in b for b in conv.bot_bodies):
                conv.status = "ended"
                return end("Continued frustration after apology; closing.")
            conv.status = "ended"
            body = (
                "Maaf kijiye, pareshan karne ka iraada nahi tha — ab aage message nahi karungi. "
                "Kabhi zarurat ho toh bas 'Hi Vera' bhej dijiye. 🙏"
                if hi
                else "Sorry for the bother — I won't message again. If you ever want help with your listing, "
                "just send 'Hi Vera'. 🙏"
            )
            if customer_facing:
                body = "Sorry for the trouble — we won't message you again. 🙏"
            return send(body, "none", "Merchant frustrated; one-line apology with an opt-back-in path, then close.")

        if cls.intent == Intent.OFF_TOPIC:
            label = cls.off_topic_label or "that"
            if label == "GST/tax filing":
                lead = "GST/tax filing is best handled by your CA — that's outside what I can help with."
            else:
                lead = f"That one ({label}) is outside what I can help with, sorry."
            body = (
                f"{lead} Wapas {conv.plan.topic} pe: reply YES and I'll {conv.plan.offer}."
                if hi
                else f"{lead} Coming back to {conv.plan.topic}: reply YES and I'll {conv.plan.offer}."
            )
            return send(body, "binary_yes_no", "Out-of-scope ask declined politely; redirected to the original thread.")

        if cls.intent == Intent.LATER:
            conv.status = "waiting"
            return wait(cls.wait_seconds, f"Merchant asked for time; backing off {cls.wait_seconds // 60} min.")

        if cls.intent == Intent.DECLINE:
            conv.status = "ended"
            return end("Merchant declined; closing without pushing further.")

        if cls.intent == Intent.SLOT_CHOICE and conv.plan.slots and cls.slot_index is not None:
            slot = conv.plan.slots[cls.slot_index]
            return self._book_slot(conv, slot, hi)

        if cls.intent == Intent.ACK:
            if conv.committed:
                conv.status = "ended"
                return end("Work delivered and acknowledged; closing the thread.")
            body = f"Glad to help. Reply YES whenever you're ready and I'll {conv.plan.offer}."
            return send(body, "binary_yes_no", "Polite acknowledgement; leave one low-friction next step.")

        if cls.intent == Intent.COMMIT:
            return await self._commit(conv, message, cls, hi, customer_facing)

        # QUESTION / OTHER: open-ended. Try the LLM, fall back to a safe template.
        llm_result = await self._ask_llm(conv, message, cls)
        if llm_result:
            return llm_result
        if customer_facing:
            body = "Thanks for the message! Our team will check and get back to you today."
            return send(body, "none", "Customer question answered by merchant team; no invented details.")
        if cls.intent == Intent.QUESTION:
            body = (
                f"Good question — I'll fold that into {conv.plan.topic}. Quickest next step: reply YES and I'll {conv.plan.offer}."
            )
        else:
            body = f"Got it, noted. Reply YES and I'll {conv.plan.offer}."
        return send(body, "binary_yes_no", "Open-ended reply; keep the thread moving with one clear next step.")

    async def _commit(
        self, conv: Conversation, message: str, cls: Classification, hi: bool, customer_facing: bool
    ) -> dict[str, Any]:
        if customer_facing:
            if conv.plan.slots and len(conv.plan.slots) == 1:
                return self._book_slot(conv, conv.plan.slots[0], hi)
            if conv.plan.slots:
                options = ", ".join(f"{i + 1} for {s}" for i, s in enumerate(conv.plan.slots))
                return send(f"Great! Reply {options}.", "multi_choice_slot", "Customer agreed; offer the open slots.")
            conv.committed = True
            note = conv.plan.booking_note or "We'll WhatsApp you a confirmed time today."
            return send(f"Great, noted! {note}", "none", "Customer agreed; confirm next step.")

        if conv.committed:
            conv.status = "ended"
            body = f"Confirmed ✅ {conv.plan.done_note}. I'll share how it performs next week."
            return send(body, "none", "Merchant confirmed; executing and closing the loop with a results promise.")

        conv.committed = True
        llm_result = await self._ask_llm(conv, message, cls)
        if llm_result and not is_qualifying(llm_result.get("body", "")):
            return llm_result
        deliverable = f"\n\n{conv.plan.deliverable}\n\n" if conv.plan.deliverable else " "
        opener = "Ho gaya! " if hi else "Done — "
        closer = " Bas ek word." if hi else ""
        action = conv.plan.commit_action
        if hi and action:
            action = action[0].upper() + action[1:]
        body = f"{opener}{action} now.{deliverable}Reply CONFIRM and I'll {conv.plan.confirm_what}.{closer}"
        return send(
            body.replace("  ", " ").strip(),
            "binary_confirm_cancel",
            "Merchant committed; switched from pitch to action immediately with one confirm step.",
        )

    def _book_slot(self, conv: Conversation, slot: str, hi: bool) -> dict[str, Any]:
        conv.booked_slot = slot
        conv.committed = True
        body = (
            f"Booked ✅ {slot}. Aapko ek reminder bhi bhej denge. Time change karna ho toh bas reply karein."
            if hi
            else f"Booked ✅ {slot}. We'll send you a reminder before the visit. Reply here if you need to change it."
        )
        return send(body, "none", f"Customer picked a slot; confirmed booking for {slot}.")

    # ------------------------------------------------------------------ helpers
    def _contexts(self, conv: Conversation) -> dict[str, Any]:
        merchant = self.store.get("merchant", conv.merchant_id)
        category = self.store.get("category", (merchant or {}).get("category_slug"))
        return {
            "merchant": merchant,
            "category": category,
            "customer": self.store.get("customer", conv.customer_id),
            "trigger": self.store.get("trigger", conv.trigger_id),
        }

    @staticmethod
    def _update_language(conv: Conversation, message: str) -> None:
        detected = detect(message)
        if detected == EN and len(message.split()) <= 3:
            return  # "yes" / "ok" carry no language signal
        conv.language = HI_EN if detected in {HI_EN, "hi"} else EN

    def _finalize(self, conv: Conversation, result: dict[str, Any]) -> dict[str, Any]:
        if result.get("action") != "send":
            return result
        body = (result.get("body") or "").strip()
        if not body:
            conv.status = "ended"
            return end("Nothing useful left to say; closing rather than sending an empty message.")
        if conv.has_sent(body):
            alt = f"{body} (Just reply here whenever it suits you.)"
            if conv.has_sent(alt):
                conv.status = "ended"
                return end("Would only repeat an earlier message; closing instead.")
            body = alt
        result["body"] = body
        result.setdefault("cta", "open_ended")
        conv.add_bot(body, result["cta"])
        return result
