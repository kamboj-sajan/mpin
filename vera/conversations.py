"""Conversation and per-merchant engagement state."""

from __future__ import annotations

import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .classify import normalize


@dataclass
class Plan:
    """What the opening message offered, so replies can execute it instead of re-pitching."""

    topic: str = "your Google profile"
    offer: str = "draft 3 Google posts for this week"
    commit_action: str = "drafting 3 Google posts for this week"
    confirm_what: str = "publish them"
    done_note: str = "it's done"  # stated once the merchant confirms
    deliverable: str = ""  # optional ready-made artifact shown on commit
    slots: list[str] = field(default_factory=list)  # booking flows (customer-facing)
    booking_note: str = ""


@dataclass
class Conversation:
    conversation_id: str
    merchant_id: str | None
    customer_id: str | None = None
    trigger_id: str | None = None
    kind: str = "unknown"
    send_as: str = "vera"
    language: str = "en"
    plan: Plan = field(default_factory=Plan)
    turns: list[dict[str, Any]] = field(default_factory=list)
    status: str = "open"  # open | waiting | ended
    auto_reply_count: int = 0
    committed: bool = False
    booked_slot: str | None = None

    @property
    def bot_bodies(self) -> list[str]:
        return [t["body"] for t in self.turns if t["role"] == "bot"]

    def add_bot(self, body: str, cta: str = "") -> None:
        self.turns.append({"role": "bot", "body": body, "cta": cta})

    def add_inbound(self, role: str, body: str) -> None:
        self.turns.append({"role": role, "body": body})

    def has_sent(self, body: str) -> bool:
        target = normalize(body)
        return any(normalize(b) == target for b in self.bot_bodies)


class ConversationBook:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.conversations: dict[str, Conversation] = {}
        # Per-sender inbound text counts, across conversations: auto-replies often arrive
        # on a fresh conversation each time.
        self._inbound_seen: dict[str, Counter] = defaultdict(Counter)
        self.auto_replies: Counter = Counter()  # sender -> consecutive auto-reply count
        self.opted_out: set[str] = set()  # merchant or customer ids we must not message
        self.sent_suppression_keys: set[str] = set()
        self.sent_triggers: set[str] = set()

    def get(self, conversation_id: str) -> Conversation | None:
        return self.conversations.get(conversation_id)

    def start(self, conv: Conversation) -> Conversation:
        with self._lock:
            self.conversations[conv.conversation_id] = conv
        return conv

    def get_or_stub(self, conversation_id: str, merchant_id: str | None, customer_id: str | None) -> Conversation:
        with self._lock:
            conv = self.conversations.get(conversation_id)
            if conv is None:
                conv = Conversation(
                    conversation_id=conversation_id,
                    merchant_id=merchant_id,
                    customer_id=customer_id,
                    send_as="merchant_on_behalf" if customer_id else "vera",
                )
                self.conversations[conversation_id] = conv
            return conv

    def note_inbound(self, sender: str, text: str) -> bool:
        """Record an inbound text; return True if this sender already sent the same text."""
        key = normalize(text)
        with self._lock:
            seen = self._inbound_seen[sender][key] > 0
            self._inbound_seen[sender][key] += 1
        return seen and len(key) > 12  # ignore short repeats like "yes"/"ok"

    def conversations_for(self, merchant_id: str) -> list[Conversation]:
        return [c for c in self.conversations.values() if c.merchant_id == merchant_id]

    def clear(self) -> None:
        with self._lock:
            self.conversations.clear()
            self._inbound_seen.clear()
            self.auto_replies.clear()
            self.opted_out.clear()
            self.sent_suppression_keys.clear()
            self.sent_triggers.clear()
