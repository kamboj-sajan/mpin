"""Fallback plan for conversations the bot did not open itself."""

from __future__ import annotations

from typing import Any

from .conversations import Plan


def active_offers(merchant: dict[str, Any] | None) -> list[str]:
    if not merchant:
        return []
    return [o.get("title", "") for o in merchant.get("offers", []) if o.get("status") == "active" and o.get("title")]


def default_plan(merchant: dict[str, Any] | None) -> Plan:
    offers = active_offers(merchant)
    if offers:
        return Plan(
            topic="your Google profile",
            offer=f"draft 3 Google posts built around your '{offers[0]}' offer",
            commit_action=f"drafting 3 Google posts around '{offers[0]}'",
            confirm_what="schedule them for this week",
            done_note="your 3 posts are scheduled for this week",
        )
    return Plan()
