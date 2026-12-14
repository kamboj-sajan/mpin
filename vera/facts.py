"""Verified facts pulled from the four contexts.

Every number or name a message may quote comes from here, already formatted. The
templates use it directly and the LLM gets it as its only source of truth, so
neither has a reason to invent data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .language import prefers_code_mix

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def money(value: Any) -> str:
    try:
        n = int(float(str(value).replace(",", "").replace("₹", "")))
    except ValueError:
        return f"₹{value}"
    s = str(n)
    if len(s) > 3:  # Indian grouping: 1,23,456
        head, tail = s[:-3], s[-3:]
        head = re.sub(r"(\d)(?=(\d{2})+$)", r"\1,", head)
        s = f"{head},{tail}"
    return f"₹{s}"


def pct(x: Any, signed: bool = False) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if abs(v) <= 1.5:  # stored as a fraction
        v *= 100
    v = round(v)
    return f"{v:+d}%" if signed else f"{abs(v)}%"


def num(x: Any) -> str:
    try:
        return f"{int(x):,}"
    except (TypeError, ValueError):
        return str(x)


def short_date(iso: str | None) -> str:
    """'2026-11-12' or a full ISO timestamp -> '12 Nov'."""
    if not iso:
        return ""
    try:
        d = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except ValueError:
        return str(iso)
    return f"{d.day} {MONTHS[d.month - 1]}"


def humanize(slug: str | None) -> str:
    return (slug or "").replace("_", " ").strip()


def parse_now(now: str | None) -> datetime | None:
    if not now:
        return None
    try:
        return datetime.fromisoformat(now.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass
class Facts:
    category: dict[str, Any]
    merchant: dict[str, Any]
    trigger: dict[str, Any]
    customer: dict[str, Any] | None = None
    now: datetime | None = None

    # ---------------------------------------------------------------- identity
    @property
    def slug(self) -> str:
        return self.merchant.get("category_slug") or self.category.get("slug", "")

    @property
    def identity(self) -> dict[str, Any]:
        return self.merchant.get("identity", {})

    @property
    def name(self) -> str:
        return self.identity.get("name", "your business")

    @property
    def owner(self) -> str:
        return self.identity.get("owner_first_name") or ""

    @property
    def salutation(self) -> str:
        owner = self.owner
        if not owner:
            return f"{self.name} team"
        if self.slug == "dentists" and not owner.lower().startswith("dr"):
            return f"Dr. {owner}"
        return owner

    @property
    def locality(self) -> str:
        return self.identity.get("locality", "")

    @property
    def city(self) -> str:
        return self.identity.get("city", "")

    @property
    def code_mix(self) -> bool:
        """Merchant-facing Hindi-English mix: merchant speaks Hindi and the vertical's voice allows it."""
        langs = [l.lower() for l in self.identity.get("languages", [])]
        voice_mix = str(self.category.get("voice", {}).get("code_mix", "")).startswith("hindi")
        return "hi" in langs and voice_mix

    # ---------------------------------------------------------------- performance
    @property
    def perf(self) -> dict[str, Any]:
        return self.merchant.get("performance", {})

    @property
    def peer(self) -> dict[str, Any]:
        return self.category.get("peer_stats", {})

    def ctr_vs_peer(self) -> tuple[str, str] | None:
        ctr, peer = self.perf.get("ctr"), self.peer.get("avg_ctr")
        if ctr is None or peer is None:
            return None
        return f"{float(ctr) * 100:.1f}%", f"{float(peer) * 100:.1f}%"

    def worst_delta(self) -> tuple[str, float] | None:
        d = self.perf.get("delta_7d", {})
        candidates = [(k.replace("_pct", ""), v) for k, v in d.items() if isinstance(v, (int, float))]
        if not candidates:
            return None
        return min(candidates, key=lambda kv: kv[1])

    def best_delta(self) -> tuple[str, float] | None:
        d = self.perf.get("delta_7d", {})
        candidates = [(k.replace("_pct", ""), v) for k, v in d.items() if isinstance(v, (int, float))]
        if not candidates:
            return None
        return max(candidates, key=lambda kv: kv[1])

    # ---------------------------------------------------------------- offers
    @property
    def active_offers(self) -> list[str]:
        return [o["title"] for o in self.merchant.get("offers", []) if o.get("status") == "active" and o.get("title")]

    @property
    def expired_offers(self) -> list[str]:
        return [o["title"] for o in self.merchant.get("offers", []) if o.get("status") != "active" and o.get("title")]

    @property
    def catalog_offers(self) -> list[str]:
        return [o["title"] for o in self.category.get("offer_catalog", []) if o.get("title")]

    def offer_matching(self, *keywords: str) -> str | None:
        for title in self.active_offers:
            if any(k.lower() in title.lower() for k in keywords):
                return title
        return None

    def premium_offer(self) -> str | None:
        """The highest-priced active offer, for festive/premium packages."""
        priced = []
        for title in self.active_offers:
            m = re.search(r"₹\s?([\d,]+)", title)
            if m:
                priced.append((int(m.group(1).replace(",", "")), title))
        return max(priced)[1] if priced else None

    def suggested_offer(self) -> str | None:
        """An active offer if there is one, else the first service+price item from the catalog."""
        if self.active_offers:
            return self.active_offers[0]
        priced = [o for o in self.category.get("offer_catalog", []) if o.get("type") == "service_at_price"]
        return (priced[0] if priced else (self.category.get("offer_catalog") or [{}])[0]).get("title")

    # ---------------------------------------------------------------- knowledge
    def digest_item(self, item_id: str | None = None, kind: str | None = None) -> dict[str, Any] | None:
        digest = self.category.get("digest", [])
        if item_id:
            for d in digest:
                if d.get("id") == item_id:
                    return d
        if kind:
            for d in digest:
                if d.get("kind") == kind:
                    return d
        return None

    def seasonal_beat(self, *keywords: str) -> str | None:
        for beat in self.category.get("seasonal_beats", []):
            note = beat.get("note", "")
            if any(k.lower() in note.lower() or k.lower() in beat.get("month_range", "").lower() for k in keywords):
                return f"{beat.get('month_range')}: {note}"
        return None

    def current_seasonal_beat(self) -> str | None:
        if not self.now:
            return None
        month = MONTHS[self.now.month - 1]
        for beat in self.category.get("seasonal_beats", []):
            rng = beat.get("month_range", "")
            if _month_in_range(month, rng):
                return beat.get("note")
        return None

    def review_theme(self, sentiment: str | None = None) -> dict[str, Any] | None:
        themes = self.merchant.get("review_themes", [])
        if sentiment:
            themes = [t for t in themes if t.get("sentiment") == sentiment]
        return max(themes, key=lambda t: t.get("occurrences_30d", 0)) if themes else None

    def last_message(self, sender: str) -> str | None:
        for turn in reversed(self.merchant.get("conversation_history", [])):
            if turn.get("from") == sender:
                return turn.get("body")
        return None

    # ---------------------------------------------------------------- customer
    @property
    def cust_identity(self) -> dict[str, Any]:
        return (self.customer or {}).get("identity", {})

    @property
    def cust_name(self) -> str:
        """Who the message addresses (the parent for a child's profile)."""
        raw = self.cust_identity.get("name", "")
        m = re.search(r"\(parent:\s*([^)]+)\)", raw)
        if m:
            return m.group(1).strip()
        if raw.startswith("("):
            return ""
        return raw.strip()

    @property
    def cust_subject(self) -> str:
        """Who the service is for (the child when a parent is addressed)."""
        raw = self.cust_identity.get("name", "")
        return re.sub(r"\s*\(.*\)", "", raw).strip()

    @property
    def cust_lang(self) -> str:
        return (self.cust_identity.get("language_pref") or "").lower()

    @property
    def cust_code_mix(self) -> bool:
        return prefers_code_mix(self.cust_lang)

    @property
    def cust_greeting(self) -> str:
        lang = self.cust_lang
        if lang.startswith("ta"):
            return "Vanakkam"
        if lang.startswith("te") or lang.startswith("kn"):
            return "Namaskara" if lang.startswith("kn") else "Namaskaram"
        if lang == "hi" or self.cust_identity.get("senior_citizen"):
            return "Namaste"
        return "Hi"

    @property
    def relationship(self) -> dict[str, Any]:
        return (self.customer or {}).get("relationship", {})

    @property
    def prefs(self) -> dict[str, Any]:
        return (self.customer or {}).get("preferences", {})

    def can_message_customer(self) -> tuple[bool, str]:
        if not self.customer:
            return False, "customer context missing"
        if self.prefs.get("reminder_opt_in") is False:
            return False, "customer has not opted in to reminders"
        if self.prefs.get("channel") in {"none_recorded", None} and not self.cust_name:
            return False, "no reachable channel recorded"
        return True, ""

    # ---------------------------------------------------------------- export
    def sheet(self) -> dict[str, Any]:
        """Flat, pre-formatted fact sheet handed to the LLM."""
        perf = self.perf
        sheet: dict[str, Any] = {
            "category": self.slug,
            "merchant_name": self.name,
            "salutation": self.salutation,
            "locality": ", ".join(x for x in (self.locality, self.city) if x),
            "merchant_languages": self.identity.get("languages", []),
            "write_in_hindi_english_mix": self.code_mix,
            "performance_30d": {k: perf.get(k) for k in ("views", "calls", "directions", "leads") if k in perf},
            "ctr_vs_peer": self.ctr_vs_peer(),
            "change_7d": {k: pct(v, signed=True) for k, v in perf.get("delta_7d", {}).items()},
            "active_offers": self.active_offers,
            "expired_offers": self.expired_offers,
            "category_offer_catalog": self.catalog_offers,
            "customer_aggregate": self.merchant.get("customer_aggregate", {}),
            "signals": self.merchant.get("signals", []),
            "review_themes": self.merchant.get("review_themes", []),
            "subscription": self.merchant.get("subscription", {}),
            "last_vera_message": self.last_message("vera"),
            "last_merchant_message": self.last_message("merchant"),
            "peer_stats": self.peer,
        }
        if self.customer:
            sheet["customer"] = {
                "address_as": self.cust_name,
                "service_for": self.cust_subject,
                "greeting": self.cust_greeting,
                "language_pref": self.cust_lang,
                "state": self.customer.get("state"),
                "relationship": self.relationship,
                "preferences": self.prefs,
            }
        return sheet


def _month_in_range(month: str, rng: str) -> bool:
    parts = [p.strip()[:3] for p in rng.split("-")]
    if not parts or parts[0] not in MONTHS:
        return False
    if len(parts) == 1 or parts[1] not in MONTHS:
        return month == parts[0]
    a, b, m = MONTHS.index(parts[0]), MONTHS.index(parts[1]), MONTHS.index(month)
    return a <= m <= b if a <= b else (m >= a or m <= b)
