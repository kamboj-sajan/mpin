"""LLM prompts: rewrite a verified template draft, and answer open-ended replies.

The LLM never starts from a blank page. It receives the verified fact sheet and the
template draft (which already passes every check), and is asked to make it sharper
and more natural without adding facts. Anything it returns is validated again.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any

from .classify import Classification, Intent
from .conversations import Conversation
from .facts import Facts
from .llm import GeminiClient, LLMUnavailable
from .replies import is_qualifying, send
from .templates import Draft, split_sentences
from .validate import check, known_numbers

VOICE_NOTES = {
    "dentists": "Clinical peer talking to a doctor: precise, calm, technical terms welcome, cite sources, never hype.",
    "salons": "Warm, practical fellow operator: friendly, concrete services and prices, light emoji at most.",
    "restaurants": "Busy operator to operator: covers, orders, delivery, combos; quick and practical.",
    "gyms": "Coach to gym owner: energetic but disciplined, retention and conversion language, no body-shaming.",
    "pharmacies": "Trustworthy neighbourhood pharmacist: exact molecules, batches, dates; respectful and precise.",
}

COMPOSE_SYSTEM = """You write WhatsApp messages for Vera, magicpin's assistant for Indian local merchants.

You get a VERIFIED DRAFT plus the only facts you may use. Rewrite the draft so it is sharper, warmer and more natural for this exact reader. Rules:
1. Use ONLY facts, names, numbers, dates and offers that appear in the draft or the FACTS. Never invent statistics, prices, slots, competitor names, research or outcomes. If unsure, leave it out.
2. Keep EVERY number, percentage, rupee amount, date and source the draft uses, written the same way. Dropping or blurring one ("down 8%" -> "down a bit") makes the rewrite unusable. Keep reassurances the draft gives (e.g. "no commitment").
3. Keep the SAME single call to action as the draft, as the LAST sentence (same offer, same reply keyword such as YES / 1 or 2 / CONFIRM). Never add a second ask.
4. No URLs. No preamble ("I hope you're well"), no self-introduction, no hype, no ALL CAPS words except the reply keyword.
5. Voice: {voice}
6. Language: {language}
7. Length: similar to the draft (roughly 250-550 characters), unless the draft is a multi-line draft artifact; keep its structure then.
8. Never use these words: {taboo}.
{audience}
Return JSON only: {{"body": "<message>", "rationale": "<one sentence: why this message, why now, which lever>"}}"""

REPLY_SYSTEM = """You are Vera, magicpin's WhatsApp assistant for Indian local merchants, continuing a live conversation.
Write the next message. Rules:
1. Use ONLY the FACTS and the conversation. Never invent numbers, prices, slots, results or capabilities. If the answer is not in the facts, say you'll check and come back, then keep the next step.
2. Move the conversation forward with exactly ONE call to action as the last sentence.
3. If the merchant has agreed to something, act on it: say what you are doing now and ask only for a final CONFIRM. Do NOT ask qualifying questions (never "would you", "do you", "how about", "what if").
4. No URLs, no re-introducing yourself, no hype. 1-4 short sentences.
5. Voice: {voice}
6. Language: {language}
{audience}
Return JSON only: {{"body": "<message>", "cta": "binary_yes_no|binary_confirm_cancel|open_ended|none", "rationale": "<one sentence>"}}"""


def _language_rule(code_mix: bool, pref: str = "") -> str:
    if pref == "hi":
        return "Write in Roman-script Hindi (Hinglish), respectful (aap, ji)."
    if code_mix:
        return "Natural Hindi-English code-mix as Indian business owners text (mostly English with Hindi connectors), Roman script only."
    return "Plain, simple Indian English."


def _taboo(category: dict[str, Any]) -> str:
    terms = [re.sub(r"\(.*?\)", "", t).strip() for t in category.get("voice", {}).get("vocab_taboo", [])]
    return ", ".join(t for t in terms if t) or "none"


def _audience(draft_send_as: str, f: Facts) -> str:
    if draft_send_as == "merchant_on_behalf":
        return (
            f"9. This message goes to the merchant's CUSTOMER, sent from {f.name}'s WhatsApp in the merchant team's voice "
            f"(\"we\"), addressed to {f.cust_name or 'the customer'}. Keep the greeting style of the draft. No medical claims."
        )
    return f"9. This message goes to the merchant; address them as \"{f.salutation}\"."


def _digest_items(f: Facts, payload: dict[str, Any]) -> list[dict[str, Any]]:
    ids = {payload.get(k) for k in ("top_item_id", "digest_item_id", "alert_id") if payload.get(k)}
    items = [d for d in f.category.get("digest", []) if d.get("id") in ids]
    return items or f.category.get("digest", [])[:2]


def make_rewriter(client: GeminiClient):
    async def rewrite(draft: Draft, f: Facts) -> Draft | None:
        payload = f.trigger.get("payload", {}) or {}
        customer_pref = f.cust_lang if draft.send_as == "merchant_on_behalf" else ""
        code_mix = f.cust_code_mix if draft.send_as == "merchant_on_behalf" else f.code_mix
        system = COMPOSE_SYSTEM.format(
            voice=VOICE_NOTES.get(f.slug, "Helpful, specific, peer tone."),
            language=_language_rule(code_mix, customer_pref),
            taboo=_taboo(f.category),
            audience=_audience(draft.send_as, f),
        )
        user = json.dumps(
            {
                "trigger": {"kind": draft.kind, "urgency": f.trigger.get("urgency"), "payload": payload},
                "facts": f.sheet(),
                "relevant_digest_items": _digest_items(f, payload),
                "category_tone_examples": f.category.get("voice", {}).get("tone_examples", []),
                "verified_draft": draft.body,
                "draft_call_to_action_type": draft.cta,
            },
            ensure_ascii=False,
            default=str,
        )
        try:
            out = await client.chat_json(system, user)
        except LLMUnavailable:
            return None
        body = str(out.get("body", "")).strip()
        if not body or not _keeps_cta(draft, body):
            return None
        sentences = split_sentences(body)
        params = [draft.template_params[0], (sentences[1] if len(sentences) > 2 else sentences[0])[:240], sentences[-1][:240]]
        rationale = str(out.get("rationale") or draft.rationale).strip()
        return dataclasses.replace(draft, body=body, rationale=rationale, template_params=params, source="llm")

    return rewrite


def _keeps_cta(draft: Draft, body: str) -> bool:
    if draft.cta == "multi_choice_slot":
        return all(slot in body for slot in draft.plan.slots)
    if draft.cta in {"binary_yes_no", "binary_confirm_cancel"}:
        keyword = "CONFIRM" if draft.cta == "binary_confirm_cancel" else "YES"
        return keyword in body
    return True


def make_reply_responder(client: GeminiClient, store):
    async def respond(conv: Conversation, message: str, cls: Classification, ctx: dict[str, Any]) -> dict[str, Any] | None:
        merchant, category = ctx.get("merchant") or {}, ctx.get("category") or {}
        trigger = ctx.get("trigger") or {"kind": conv.kind, "payload": {}}
        f = Facts(category=category, merchant=merchant, trigger=trigger, customer=ctx.get("customer"))
        customer_facing = conv.send_as == "merchant_on_behalf"
        system = REPLY_SYSTEM.format(
            voice=VOICE_NOTES.get(f.slug, "Helpful, specific, peer tone."),
            language=_language_rule(conv.language == "hi-en", f.cust_lang if customer_facing else ""),
            audience=_audience(conv.send_as, f) if merchant else "",
        )
        user = json.dumps(
            {
                "conversation": conv.turns[-8:],
                "latest_message": message,
                "merchant_intent": cls.intent.value,
                "what_we_offered": {
                    "topic": conv.plan.topic,
                    "offer": conv.plan.offer,
                    "if_they_agree_we_are": conv.plan.commit_action,
                    "final_step_needs_confirm_to": conv.plan.confirm_what,
                },
                "facts": f.sheet() if merchant else {},
            },
            ensure_ascii=False,
            default=str,
        )
        try:
            out = await client.chat_json(system, user, max_tokens=600)
        except LLMUnavailable:
            return None
        body = str(out.get("body", "")).strip()
        if not body or conv.has_sent(body):
            return None
        if cls.intent == Intent.COMMIT and is_qualifying(body):
            return None
        allowed = known_numbers(category, merchant, trigger, ctx.get("customer"), f.sheet() if merchant else {}, conv.turns, message)
        if check(body, category, allowed_numbers=allowed):
            return None
        cta = out.get("cta") if out.get("cta") in {"binary_yes_no", "binary_confirm_cancel", "open_ended", "none"} else "open_ended"
        return send(body, cta, str(out.get("rationale") or "LLM reply grounded in the merchant's facts."))

    return respond
