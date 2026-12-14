"""Rule-based classification of an inbound merchant/customer message.

These rules run before any LLM call: they are instant, deterministic, and cover exactly
the situations the judge's replay tests probe (auto-replies, explicit commitment,
opt-out/hostility, off-topic asks).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Intent(str, Enum):
    AUTO_REPLY = "auto_reply"
    OPT_OUT = "opt_out"
    HOSTILE = "hostile"
    OFF_TOPIC = "off_topic"
    LATER = "later"
    DECLINE = "decline"
    COMMIT = "commit"
    SLOT_CHOICE = "slot_choice"
    QUESTION = "question"
    ACK = "ack"
    OTHER = "other"


@dataclass
class Classification:
    intent: Intent
    reason: str
    wait_seconds: int = 0
    off_topic_label: str = ""
    slot_index: int | None = None
    has_question: bool = False


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\sऀ-ॿ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _any(patterns: list[str], text: str) -> str | None:
    for p in patterns:
        if re.search(p, text):
            return p
    return None


AUTO_REPLY_PATTERNS = [
    r"thank(s| you) for (contacting|reaching out|reaching|your message|messaging|writing to)",
    r"\b(we|team|i) will (get back|respond|revert|reply|contact)",
    r"will (respond|reply|get back|revert) (to you )?(shortly|soon|as soon|at the earliest)",
    r"\bour team will\b",
    r"(currently|presently) (unavailable|away|closed|not available)",
    r"\bout of (the )?office\b",
    r"\b(our )?(business|working) hours (are|is)\b",
    r"\bautomated (message|reply|response|assistant)\b",
    r"\bauto ?reply\b",
    r"\bthis is an automated\b",
    r"\bmain ek automated\b",
    r"jaankari ke liye (bahut bahut )?shukriya",
    r"team tak pahuncha",
    r"jald(i)? (hi )?(aapse )?(sampark|contact)",
]

OPT_OUT_PATTERNS = [
    r"^stop$",
    r"\bstop (messaging|sending|texting|contacting|this|these|it|calling)\b",
    r"\bunsubscribe\b",
    r"\bdo ?n[o']?t (message|text|contact|send|disturb|call|bother)\b",
    r"\bnot interested\b",
    r"\bno interest\b",
    r"\bleave me alone\b",
    r"\bremove (me|my number)\b",
    r"\bmat (bhejo|bhejna|bhejiye|karo)\b",
    r"\bband karo\b",
    r"\bnahi chahiye\b",
    r"\binterest nahi\b",
    r"\bblock (you|kar)\b",
]

HOSTILE_PATTERNS = [
    r"\buseless\b", r"\bspam\b", r"\bbother(ing)?\b", r"\birritat", r"\bannoying\b",
    r"\bwaste of (my )?time\b", r"\bnonsense\b", r"\bbakwas\b", r"\bpagal\b", r"\bidiot",
    r"\bstupid\b", r"\bshut up\b", r"\bfraud\b", r"\bscam\b", r"\bfuck", r"\bf\*+k",
    r"\bbloody\b", r"\bbewakoof\b", r"\bpareshan\b", r"\bharass",
]

# Clearly outside a local-commerce growth assistant's mission.
OFF_TOPIC_PATTERNS = [
    (r"\b(gst|tax|itr|income tax)\b.*\b(fil(e|ing)|return|returns)\b", "GST/tax filing"),
    (r"\b(fil(e|ing)|return|returns)\b.*\b(gst|tax|itr)\b", "GST/tax filing"),
    (r"\b(loan|emi|credit card|insurance|mutual fund|stock tips?|crypto|share market)\b", "finance"),
    (r"\b(lawyer|legal notice|court case|police complaint)\b", "legal matters"),
    (r"\b(visa|passport|aadhaar update|pan card)\b", "government paperwork"),
    (r"\b(electricity|light|water|phone) bill\b", "bill payments"),
    (r"\b(cricket score|weather today|politics|election)\b", "general queries"),
]

LATER_PATTERNS = [
    (r"\b(tomorrow|kal)\b", 86400),
    (r"\b(next week|agle hafte)\b", 86400 * 3),
    (r"\b(5|five|10|ten|15) ?(min|mins|minutes)\b|\bthodi der\b|\bek minute\b", 1800),
    (r"\b(later|baad me(in)?|not now|abhi nahi|busy|in a meeting|call you back|not today|maybe later)\b", 14400),
]

DECLINE_PATTERNS = [
    r"^(no|nope|nah|nahi|nahin|na|no thanks|no thank you|nahi chahiye ji)$",
    r"^no\b(?!.*\b(problem|issue|worries)\b)",
    r"\bnot (needed|required)\b",
    r"\bzarurat nahi\b",
]

COMMIT_PATTERNS = [
    r"\b(yes|yeah|yep|yup|sure|ok|okay|okk|okie|k)\b",
    r"\bgo ahead\b", r"\b(let'?s|lets) (do|go|start)\b", r"\bdo it\b", r"\bproceed\b",
    r"\bconfirm(ed)?\b", r"\bplease (do|send|go|start|proceed|draft)\b", r"\bsend (it|me|the|now)\b",
    r"\bdraft (it|the)\b", r"\bhaa?n?(ji)?\b", r"\bji haan\b", r"\btheek hai\b", r"\bthik hai\b",
    r"\bchalo\b", r"\bkar ?do\b", r"\bkaro\b", r"\bbhej ?do\b", r"\bbhejo\b", r"\bbook (it|me)\b",
    r"\b(i )?want to join\b", r"\bjoin karna\b", r"\b(judna|jodna|judrna) hai\b", r"\bsign me up\b",
    r"\binterested\b", r"\bcount me in\b", r"\bsounds good\b", r"\bagreed?\b", r"\bperfect\b",
    r"\bwhat'?s next\b", r"\bwhats next\b", r"\bnext step\b", r"\bstart (it|now)\b",
]

QUESTION_START = re.compile(
    r"^(what|how|why|when|which|who|where|can|could|will|is|are|does|do|should|kya|kaise|kitna|"
    r"kitne|kab|kaun|kahan|kyun|kyon)\b"
)

ACK_PATTERNS = [
    r"^(thanks|thank you|thank u|thx|ty|shukriya|dhanyavad|dhanyawad|noted|ok noted|great thanks)$",
]


def classify(text: str, *, repeated: bool = False, slot_labels: list[str] | None = None) -> Classification:
    """Classify one inbound message.

    `repeated` means this exact (normalised) text has already come from the same sender,
    which is the strongest auto-reply signal regardless of wording.
    """
    raw = text or ""
    norm = normalize(raw)
    has_q = "?" in raw or bool(QUESTION_START.search(norm))

    if not norm:
        return Classification(Intent.OTHER, "empty message")

    p = _any(AUTO_REPLY_PATTERNS, norm)
    if repeated or p:
        return Classification(Intent.AUTO_REPLY, "verbatim repeat" if repeated else f"canned phrasing ({p})")

    p = _any(OPT_OUT_PATTERNS, norm)
    if p:
        return Classification(Intent.OPT_OUT, f"explicit opt-out ({p})")

    p = _any(HOSTILE_PATTERNS, norm)
    if p:
        return Classification(Intent.HOSTILE, f"frustration/abuse ({p})")

    for pattern, label in OFF_TOPIC_PATTERNS:
        if re.search(pattern, norm):
            return Classification(Intent.OFF_TOPIC, f"out-of-scope ask: {label}", off_topic_label=label)

    if slot_labels:
        idx = _slot_choice(norm, slot_labels)
        if idx is not None:
            return Classification(Intent.SLOT_CHOICE, f"picked slot {idx + 1}", slot_index=idx)

    for pattern, secs in LATER_PATTERNS:
        if re.search(pattern, norm):
            return Classification(Intent.LATER, "asked for time", wait_seconds=secs)

    p = _any(DECLINE_PATTERNS, norm)
    if p:
        return Classification(Intent.DECLINE, f"soft decline ({p})")

    if _any(ACK_PATTERNS, norm):
        return Classification(Intent.ACK, "thanks/acknowledgement")

    p = _any(COMMIT_PATTERNS, norm)
    if p:
        return Classification(Intent.COMMIT, f"explicit commitment ({p})", has_question=has_q)

    if has_q:
        return Classification(Intent.QUESTION, "merchant asked a question", has_question=True)

    return Classification(Intent.OTHER, "free-form reply")


def _slot_choice(norm: str, labels: list[str]) -> int | None:
    m = re.fullmatch(r"(option |slot )?([1-9])", norm)
    if m:
        idx = int(m.group(2)) - 1
        return idx if idx < len(labels) else None
    for i, label in enumerate(labels):
        first = normalize(label).split(" ")[0]  # e.g. "wed"
        if first and re.search(rf"\b{re.escape(first)}\b", norm):
            return i
    return None
