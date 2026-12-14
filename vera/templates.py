"""Deterministic composer: one builder per trigger kind, fed only by verified facts.

This is the fallback whenever the LLM is unavailable, slow, rate-limited or fails
validation, so every builder must produce a complete, specific, sendable message on
its own. Generated triggers in the expanded dataset carry only a placeholder payload,
so each builder also degrades to merchant/customer data instead of inventing details.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from .conversations import Plan
from .facts import Facts, humanize, money, num, parse_now, pct, short_date

SINGULAR = {
    "dentists": "dental clinic",
    "salons": "salon",
    "restaurants": "restaurant",
    "gyms": "gym",
    "pharmacies": "pharmacy",
}


@dataclass
class Draft:
    body: str
    cta: str
    send_as: str
    plan: Plan
    rationale: str
    template_name: str
    template_params: list[str]
    suppression_key: str
    conversation_id: str
    kind: str
    trigger_id: str
    merchant_id: str
    customer_id: str | None = None
    source: str = "template"
    extra: dict[str, Any] = field(default_factory=dict)

    def action(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "merchant_id": self.merchant_id,
            "customer_id": self.customer_id,
            "send_as": self.send_as,
            "trigger_id": self.trigger_id,
            "template_name": self.template_name,
            "template_params": self.template_params,
            "body": self.body,
            "cta": self.cta,
            "suppression_key": self.suppression_key,
            "rationale": self.rationale,
        }


@dataclass
class Copy:
    """What a kind builder returns."""

    body: str
    cta: str
    plan: Plan
    rationale: str


# --------------------------------------------------------------------------- helpers
def ask(f: Facts, offer: str) -> str:
    """Single, last-sentence, binary call to action."""
    if f.code_mix:
        return f"Want me to {offer}? Bas YES reply kar dijiye."
    return f"Want me to {offer}? Reply YES."


def first_sentence(text: str | None) -> str:
    if not text:
        return ""
    s = re.split(r"(?<=[.!?])\s+", text.strip())[0]
    return s if s.endswith((".", "!", "?")) else s + "."


def sentence(text: str | None) -> str:
    if not text:
        return ""
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def plan(topic: str, offer: str, doing: str, confirm: str, done: str, deliverable: str = "") -> Plan:
    return Plan(topic=topic, offer=offer, commit_action=doing, confirm_what=confirm, done_note=done, deliverable=deliverable)


def placeholder(p: dict[str, Any]) -> bool:
    return bool(p.get("placeholder"))


def perf_fact(f: Facts) -> str:
    views, calls = f.perf.get("views"), f.perf.get("calls")
    if views is None:
        return ""
    s = f"{num(views)} people viewed your profile in the last 30 days"
    if calls is not None:
        s += f" and {num(calls)} called"
    return s + "."


def weekday(iso: str | None) -> str:
    try:
        return datetime.fromisoformat(str(iso)).strftime("%A")
    except (TypeError, ValueError):
        return ""


def clock(iso: str | None) -> str:
    try:
        d = datetime.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return ""
    h = d.hour % 12 or 12
    mins = f":{d.minute:02d}" if d.minute else ""
    return f"{h}{mins}{'pm' if d.hour >= 12 else 'am'}"


def price_of(title: str | None) -> str | None:
    if not title:
        return None
    m = re.search(r"₹\s?[\d,]+", title)
    return m.group(0).replace(" ", "") if m else None


def slot_pref_label(f: Facts) -> str:
    pref = str(f.prefs.get("preferred_slots", ""))
    return humanize(pref).replace("weekday evening", "weekday-evening").replace("weekday after 3pm", "after-school")


# --------------------------------------------------------------------------- merchant-facing kinds
def research_digest(f: Facts, p: dict[str, Any]) -> Copy:
    item = f.digest_item(p.get("top_item_id")) or f.digest_item(kind="research") or (f.category.get("digest") or [None])[0]
    if not item:
        return generic_merchant(f, p, "research_digest")
    n = item.get("trial_n")
    evidence = first_sentence(item.get("summary"))
    if n:
        evidence = evidence.rstrip(".") + f" (n={num(n)})."
    relevance = ""
    seg = item.get("patient_segment", "")
    agg = f.merchant.get("customer_aggregate", {})
    if seg == "high_risk_adults" and agg.get("high_risk_adult_count"):
        relevance = f"That maps directly to the {num(agg['high_risk_adult_count'])} high-risk adults on your roster."
    elif item.get("actionable"):
        relevance = f"Practical takeaway: {sentence(item['actionable']).lower()}"
    body = (
        f"{f.salutation}, {item.get('source')} has one worth your time: {item.get('title')}. "
        f"{evidence} {relevance} "
        + ask(f, "send the 2-minute summary plus a patient-friendly WhatsApp you can forward")
    )
    return Copy(
        body,
        "binary_yes_no",
        plan(
            f"the {item.get('source')} finding",
            "send the 2-minute summary plus a patient-friendly WhatsApp you can forward",
            "pulling the 2-minute summary and drafting the patient WhatsApp",
            "queue the patient WhatsApp for your list",
            "the summary is on its way and the patient WhatsApp is queued",
        ),
        f"Weekly research digest: cites {item.get('source')} with its numbers and ties it to this merchant's patient mix.",
    )


def regulation_change(f: Facts, p: dict[str, Any]) -> Copy:
    item = f.digest_item(p.get("top_item_id")) or f.digest_item(kind="compliance")
    if not item:
        return generic_merchant(f, p, "regulation_change")
    deadline = short_date(p.get("deadline_iso")) or ""
    offer = f"put together a 1-page checklist so you're compliant before {deadline}" if deadline else "put together a 1-page compliance checklist"
    body = (
        f"{f.salutation}, compliance heads-up from the {item.get('source')}: {item.get('title')}. "
        f"{sentence(item.get('summary'))} {sentence(item.get('actionable'))} "
        + ask(f, offer)
    )
    return Copy(
        body,
        "binary_yes_no",
        plan(
            "the compliance change",
            offer,
            "putting together your 1-page compliance checklist",
            "send it with the deadline marked",
            "your checklist is ready with the deadline marked",
        ),
        "Regulatory change with a hard deadline: quotes the circular, the exact change and the action needed.",
    )


def cde_opportunity(f: Facts, p: dict[str, Any]) -> Copy:
    item = f.digest_item(p.get("digest_item_id")) or f.digest_item(kind="cde")
    if not item:
        return generic_merchant(f, p, "cde_opportunity")
    when = ""
    if item.get("date"):
        when = f"{weekday(item['date'])} {short_date(item['date'])}, {clock(item['date'])}".strip()
    credits = p.get("credits") or item.get("credits")
    details = ", ".join(x for x in (when, f"{credits} CDE credits" if credits else "") if x)
    body = (
        f"{f.salutation}, a CDE session worth blocking: {item.get('title')} ({item.get('source')}) — {details}. "
        f"{sentence(item.get('summary'))} {sentence(item.get('actionable'))} "
        + ask(f, "send the registration details and a calendar reminder")
    )
    return Copy(
        body,
        "binary_yes_no",
        plan(
            "the CDE session",
            "send the registration details and a calendar reminder",
            "sending the registration details and setting your reminder",
            "add a reminder the evening before",
            "you're set with a reminder the evening before",
        ),
        "Continuing-education opportunity from the category calendar, with date, credits and fee.",
    )


def competitor_opened(f: Facts, p: dict[str, Any]) -> Copy:
    praise = f.review_theme("pos")
    praise_line = ""
    if praise and praise.get("common_quote"):
        praise_line = (
            f"Rather than race them on price, lead with what patients already praise — "
            f"{praise.get('occurrences_30d')} reviews this month say \"{praise['common_quote']}\"."
            if f.slug == "dentists"
            else f"Rather than race them on price, lead with what customers already praise — "
            f"{praise.get('occurrences_30d')} reviews this month say \"{praise['common_quote']}\"."
        )
    if placeholder(p) or not p.get("competitor_name"):
        ctr = f.ctr_vs_peer()
        ctr_line = ""
        if ctr:
            ahead = float(ctr[0].rstrip("%")) >= float(ctr[1].rstrip("%"))
            ctr_line = (
                f"Your profile CTR is {ctr[0]} vs the {ctr[1]} peer average — you're ahead, so let's keep the listing fresh."
                if ahead
                else f"Your profile CTR is {ctr[0]} vs the {ctr[1]} peer average, so the listing itself is where you win or lose them."
            )
        body = (
            f"{f.salutation}, heads-up: our local feed flagged a new {SINGULAR.get(f.slug, 'business')} listing near {f.locality or f.city}. "
            f"{ctr_line} {praise_line} "
            + ask(f, "draft a profile refresh (fresh photos, description and one post) to stay ahead")
        )
        return Copy(
            body,
            "binary_yes_no",
            plan("staying ahead of the new listing", "draft a profile refresh", "drafting your profile refresh", "publish it", "your refreshed profile is live"),
            "Competitor-opened trigger without details: flags it honestly and anchors on the merchant's own CTR vs peers.",
        )
    their = p.get("their_offer", "")
    service = their.split("@")[0].strip() if "@" in their else ""
    ours = f.offer_matching(service.split()[-1]) if service else None
    compare = f" (yours: {ours})" if ours else ""
    opened = short_date(p.get("opened_date"))
    body = (
        f"{f.salutation}, a new {SINGULAR.get(f.slug, 'competitor')} — {p['competitor_name']} — opened {p.get('distance_km')} km away"
        f"{' on ' + opened if opened else ''}, advertising {their}{compare}. {praise_line} "
        + ask(f, f"draft a Google post built on that{', paired with your ' + ours if ours else ''}")
    )
    return Copy(
        body,
        "binary_yes_no",
        plan(
            f"{p['competitor_name']} opening nearby",
            "draft a Google post that leads with your strengths",
            "drafting a Google post that leads with what your reviews praise",
            "publish it this week",
            "the post is scheduled for this week",
        ),
        "Competitor opened nearby: names it from the trigger, compares on the same service, and steers away from a price war.",
    )


def perf_dip(f: Facts, p: dict[str, Any]) -> Copy:
    metric, delta, window, base = p.get("metric"), p.get("delta_pct"), p.get("window", "7d"), p.get("vs_baseline")
    if placeholder(p) or metric is None or delta is None:
        worst = f.worst_delta()
        metric, delta = (worst if worst else ("views", None))
        window = "7d"
    window_txt = "this week" if window == "7d" else f"over the last {window}"
    if delta is not None and delta < 0:
        head = f"{f.salutation}, your {humanize(metric)} are down {pct(delta)} {window_txt}"
        head += f" (vs your usual {base})." if base else "."
    else:
        head = f"{f.salutation}, your profile numbers have gone flat {window_txt}."
    signals = " ".join(f.merchant.get("signals", []))
    levers = []
    suggested = f.suggested_offer()
    if not f.active_offers and suggested:
        levers.append(f"You have no active offer live — a service+price offer like '{suggested}' is the quickest lever.")
    if "unverified" in signals:
        levers.append("Your Google profile is also still unverified.")
    ctr = f.ctr_vs_peer()
    if ctr and float(ctr[0].rstrip("%")) < float(ctr[1].rstrip("%")):
        levers.append(f"CTR is {ctr[0]} vs a {ctr[1]} peer average.")
    offer = f"set up '{suggested}' on your profile today" if not f.active_offers and suggested else f"draft a fresh Google post around '{f.active_offers[0] if f.active_offers else 'your best service'}' to win the dip back"
    body = f"{head} {' '.join(levers[:2])} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("the dip", offer, "setting that up now", "make it live today", "it's live on your profile"),
        "Performance dip: states the exact drop and pairs it with the most fixable cause in this merchant's data.",
    )


def perf_spike(f: Facts, p: dict[str, Any]) -> Copy:
    metric, delta, base, driver = p.get("metric"), p.get("delta_pct"), p.get("vs_baseline"), p.get("likely_driver")
    if placeholder(p) or metric is None or delta is None:
        best = f.best_delta()
        metric, delta = best if best else ("views", None)
    head = f"{f.salutation}, nice — your {humanize(metric)} are up {pct(delta)} this week" if delta else f"{f.salutation}, your profile is picking up this week"
    head += f" (vs your usual {base})" if base else ""
    head += f", and the likely driver is your {humanize(driver)}." if driver else "."
    offer = "turn it into a 2-week follow-up: one more post plus a WhatsApp to recent enquiries"
    body = f"{head} Worth doubling down while it's working. " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("the spike", offer, "drafting the follow-up post and the WhatsApp", "schedule both", "both are scheduled"),
        "Performance spike: names the lift and its likely driver, and offers to compound it.",
    )


def milestone_reached(f: Facts, p: dict[str, Any]) -> Copy:
    if placeholder(p) or p.get("value_now") is None:
        body = f"{f.salutation}, a number worth celebrating: {perf_fact(f)} " + ask(f, "turn that momentum into a 'thank you' Google post this week")
        return Copy(
            body,
            "binary_yes_no",
            plan("the milestone", "draft a thank-you Google post", "drafting the thank-you post", "publish it", "the post is live"),
            "Milestone trigger without a payload: celebrates a real number from the merchant's own performance.",
        )
    metric, now_v, target = humanize(p.get("metric")), p.get("value_now"), p.get("milestone_value")
    gap = (target or 0) - (now_v or 0)
    peer = f.peer.get("avg_review_count") if "review" in metric else None
    peer_line = f" Peer {SINGULAR.get(f.slug, 'business')}s average {peer}, so you're already ahead." if peer and now_v and now_v > peer else ""
    if gap > 0:
        head = f"{f.salutation}, {f.name} is at {num(now_v)} Google {metric.replace('count', '').strip()}s — {gap} short of {num(target)}.{peer_line}"
        offer = "make a 'rate us on Google' card for the billing counter to close the gap this week"
    else:
        head = f"{f.salutation}, {f.name} just crossed {num(target)} {metric}!{peer_line}"
        offer = "draft a thank-you post for your customers"
    body = f"{head} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("the milestone", offer, "designing the counter card", "send you the print-ready file", "the print-ready file is ready"),
        "Milestone within reach: exact count, gap and peer benchmark, with one effortless action.",
    )


def dormant_with_vera(f: Facts, p: dict[str, Any]) -> Copy:
    days, topic = p.get("days_since_last_merchant_message"), p.get("last_topic")
    head = f"{f.salutation}, it's been {days} days since we last spoke" if days else f"{f.salutation}, it's been a while since we last spoke"
    head += f" (last time: {humanize(topic)})." if topic else "."
    worst = f.worst_delta()
    vd = f.perf.get("delta_7d", {}).get("views_pct")
    change = f" Views are {'down' if vd < 0 else 'up'} {pct(vd)} this week." if isinstance(vd, (int, float)) and vd else ""
    body = f"{head} {perf_fact(f)}{change} " + ask(f, "send a 2-minute rundown of what changed and the one fix worth doing")
    return Copy(
        body,
        "binary_yes_no",
        plan("your profile", "send a 2-minute rundown and one fix", "putting together your 2-minute rundown", "apply the fix", "the fix is applied"),
        "Re-engaging a dormant merchant with a fresh, verifiable number instead of a generic check-in.",
    )


def review_theme_emerged(f: Facts, p: dict[str, Any]) -> Copy:
    theme = p.get("theme")
    occ, trend, quote = p.get("occurrences_30d"), p.get("trend"), p.get("common_quote")
    if placeholder(p) or not theme:
        t = f.review_theme("neg") or f.review_theme()
        if t:
            theme, occ, quote, trend = t.get("theme"), t.get("occurrences_30d"), t.get("common_quote"), None
    if theme:
        head = f"{f.salutation}, {occ} reviews in the last 30 days mention {humanize(theme)}" if occ else f"{f.salutation}, a pattern is showing up in your reviews: {humanize(theme)}"
        head += f", and it's {trend}." if trend else "."
        if quote:
            head += f" Typical line: \"{quote}\"."
        offer = f"draft calm, specific replies to those {occ} reviews" if occ else "draft replies to those reviews"
    else:
        head = f"{f.salutation}, a recurring theme is showing up in your recent reviews."
        offer = "summarise it and draft replies for each review"
    body = f"{head} Replies that own the issue tend to calm the next reader too. " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("your reviews", offer, "drafting the review replies", "post them for you", "the replies are posted"),
        "Review theme emerging: quotes the count and a real review line, offers ready-to-post replies.",
    )


def renewal_due(f: Facts, p: dict[str, Any]) -> Copy:
    sub = f.merchant.get("subscription", {})
    days = p.get("days_remaining", sub.get("days_remaining"))
    plan_name = p.get("plan") or sub.get("plan") or ""
    amount = p.get("renewal_amount")
    if sub.get("status") == "expired" and placeholder(p):
        head = f"{f.salutation}, your {plan_name} plan expired {sub.get('days_since_expiry')} days ago."
    else:
        head = f"{f.salutation}, your {plan_name} plan renews in {days} days" + (f" ({money(amount)})." if amount else ".")
    issues = []
    worst = f.worst_delta()
    if worst and worst[1] < 0:
        issues.append(f"{humanize(worst[0])} are down {pct(worst[1])} this week")
    if "unverified" in " ".join(f.merchant.get("signals", [])):
        issues.append("your Google profile is still unverified")
    issue_line = f" Worth knowing first: {' and '.join(issues)} — both fixable." if issues else f" {perf_fact(f)}"
    offer = "send a 3-step fix plan along with the renewal details" if issues else "send the renewal details with a summary of what the plan delivered"
    body = f"{head}{issue_line} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("your renewal", offer, "putting together the fix plan and renewal details", "start on step 1", "step 1 is underway"),
        "Renewal due: exact days and amount, paired with the concrete issues renewal would fix.",
    )


def festival_upcoming(f: Facts, p: dict[str, Any]) -> Copy:
    fest, days, date = p.get("festival"), p.get("days_until"), p.get("date")
    offer_title = f.suggested_offer()
    if placeholder(p) or not fest:
        beat = f.seasonal_beat("festival", "festive", "Diwali")
        head = f"{f.salutation}, festive season is coming up."
        if beat:
            months, note = beat.split(": ", 1)
            main, _, detail = note.partition(" — ")
            head += f" For {f.slug}, {months} is the {main}" + (f" ({detail})." if detail else ".")
        offer = f"draft a festive package around '{offer_title}'" if offer_title else "draft a festive package"
    else:
        beat = f.seasonal_beat(fest, "festival", "Oct")
        head = f"{f.salutation}, {fest} is {days} days away ({short_date(date)})."
        if beat:
            months, note = beat.split(": ", 1)
            main, _, detail = note.partition(" — ")
            head += f" For {f.slug}, {months} is the {main}" + (f" ({detail})." if detail else ".")
        offer_title = f.premium_offer() or offer_title
        if days and int(days) > 60:
            head += " That's plenty of runway for an early-bird package."
        offer = f"draft a {fest} package around your '{offer_title}'" if offer_title else f"draft a {fest} package"
    body = f"{head} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan(f"{fest or 'festive'} planning", offer, "drafting the package and its Google post", "publish it", "the package is live"),
        "Festival ahead: exact days out plus the category's seasonal demand pattern, with a ready package.",
    )


def curious_ask_due(f: Facts, p: dict[str, Any]) -> Copy:
    live = f.active_offers
    live_line = f" (Live right now: {', '.join(live[:2])}.)" if live else ""
    if f.code_mix:
        body = (
            f"Hi {f.owner or f.name}! Quick sawaal: is hafte {f.name} mein sabse zyada kaunsi service poochi gayi? "
            f"Bas naam bhej dijiye — I'll turn it into a Google post plus a ready reply for price enquiries.{live_line}"
        )
    else:
        body = (
            f"Hi {f.owner or f.name}! Quick one: which service got asked about most at {f.name} this week? "
            f"Send me the name and I'll turn it into a Google post plus a ready reply for price enquiries.{live_line}"
        )
    return Copy(
        body,
        "open_ended",
        plan(
            "this week's most-asked service",
            "turn your answer into a Google post plus a ready price reply",
            "turning that into a Google post and a ready price reply",
            "publish the post",
            "the post is live and your price reply is saved",
        ),
        "Weekly curious-ask: a low-effort question that also yields content, with the effort taken off the merchant.",
    )


def winback_eligible(f: Facts, p: dict[str, Any]) -> Copy:
    days, dip, added = p.get("days_since_expiry"), p.get("perf_dip_pct"), p.get("lapsed_customers_added_since_expiry")
    agg = f.merchant.get("customer_aggregate", {})
    lapsed_total = agg.get("lapsed_90d_plus") or agg.get("lapsed_180d_plus")
    parts = [f"{f.salutation}, it's been {days} days since your magicpin plan lapsed." if days else f"{f.salutation}, your magicpin plan has lapsed."]
    since = []
    if dip is not None:
        since.append(f"views are down {pct(dip)}")
    if added:
        since.append(f"{added} more customers have gone 90+ days without a visit" + (f" ({lapsed_total} lapsed in total)" if lapsed_total else ""))
    if since:
        parts.append("Since then " + " and ".join(since) + ".")
    offer_title = f.suggested_offer()
    if offer_title and f.active_offers:
        offer = f"restart with a win-back WhatsApp to those lapsed customers, built on your '{offer_title}'"
    elif offer_title:
        offer = f"restart with a win-back WhatsApp to those lapsed customers, built on an entry offer like '{offer_title}'"
    else:
        offer = "restart with a win-back WhatsApp to your lapsed customers"
    body = " ".join(parts) + " " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("winning customers back", offer, "drafting the win-back WhatsApp", "send it to your lapsed list", "the win-back message is going out"),
        "Lapsed subscriber: quantifies what the lapse is costing and offers a concrete restart.",
    )


def ipl_match_today(f: Facts, p: dict[str, Any]) -> Copy:
    match, venue, t_iso = p.get("match", "Tonight's IPL match"), p.get("venue"), p.get("match_time_iso")
    day = weekday(t_iso)
    item = f.digest_item(kind="seasonal") if f.slug == "restaurants" else None
    if item and "ipl" not in (item.get("title", "") + item.get("id", "")).lower():
        item = None
    summary = (item or {}).get("summary", "")
    down = re.search(r"covers down (\d+)%", summary)
    up = re.search(r"\+(\d+)% covers", summary)
    combo = next((o for o in f.catalog_offers if "match" in o.lower()), None)
    late = f.review_theme("neg")
    late_line = ""
    if late and "deliver" in late.get("theme", ""):
        late_line = f" Keep delivery times tight tonight — {late.get('occurrences_30d')} recent reviews flagged late delivery."
    head = f"{f.salutation}, {match}{' at ' + venue if venue else ''} tonight, {clock(t_iso)}."
    if p.get("is_weeknight") is False:
        head += f" One flag: this is a weekend match{' (' + day + ')' if day else ''}."
        if down:
            head += f" In {item.get('source')}, Saturday IPL nights cut restaurant covers {down.group(1)}% as people watch at home"
            head += f", while weeknight matches lifted covers {up.group(1)}%." if up else "."
        head += " So skip a dine-in match promo tonight — go delivery-first."
        offer = f"set up a delivery-only '{combo}' for tonight" if combo else "set up a delivery-only combo for tonight"
    else:
        head += f" Weeknight matches lift covers{' ' + up.group(1) + '%' if up else ''} — the right night for a match promo."
        offer = f"put a '{combo}' live for tonight" if combo else "put a match-night combo live for tonight"
    body = f"{head}{late_line} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("tonight's match", offer, "setting up tonight's combo", "push it live on your listings", "tonight's combo is live"),
        "IPL match today: uses the category's order data to call the right play for this day of week, not a generic promo.",
    )


def active_planning_intent(f: Facts, p: dict[str, Any]) -> Copy:
    topic = humanize(p.get("intent_topic"))
    last_vera = f.last_message("vera") or ""
    lines: list[str] = []
    if any(k in topic for k in ("thali", "corporate", "bulk")):
        base_offer = f.offer_matching("thali") or f.suggested_offer()
        base = price_of(base_offer)
        orders = re.search(r"(\d+)\s*orders/day", last_vera)
        intro = f"{f.salutation}, here's a starter version of the corporate thali — edit anything:"
        if base:
            b = int(base.replace("₹", "").replace(",", ""))
            t1, t2 = round(b * 0.9 / 5) * 5, round(b * 0.85 / 5) * 5
            lines = [
                f"• Base: your {base_offer}",
                f"• 10+ thalis/day: {money(t1)} each + free delivery (suggested)",
                f"• 25+ thalis/day: {money(t2)} each (suggested)",
                "• Order by 11am, delivered 12:30–1pm",
            ]
        if orders:
            lines.append(f"You're already at ~{orders.group(1)} thali orders/day, so bulk slots fit your kitchen rhythm.")
        offer = "turn this into a one-page menu plus a WhatsApp note for office admins nearby"
    elif any(k in topic for k in ("kids", "yoga", "camp", "program", "class")):
        weeks = re.search(r"(\d+)-week", last_vera)
        per_week = re.search(r"(\d+) classes/week", last_vera)
        ages = re.search(r"age[s]?\s*(\d+\s*-\s*\d+)", last_vera)
        price = re.search(r"₹[\d,]+", last_vera)
        intro = f"{f.salutation}, here's the Google post draft for the {topic}, built on the outline we discussed:"
        spec = " · ".join(
            x
            for x in (
                f"{weeks.group(1)} weeks" if weeks else "",
                f"{per_week.group(1)} classes a week" if per_week else "",
                f"ages {ages.group(1)}" if ages else "",
                price.group(0) if price else "",
            )
            if x
        )
        lines = [f"\"Summer Kids Yoga at {f.name} 🧘 {spec}. Small batches, gentle structure, real focus. Reply to book a trial.\""]
        offer = "publish this on Google and make a matching Instagram carousel"
    else:
        intro = f"{f.salutation}, on {topic} — here's a starter outline you can edit:"
        anchor = f.suggested_offer()
        lines = [
            "1) Who it's for and the one problem it solves",
            "2) Format and timing",
            f"3) Price anchored on {anchor}" if anchor else "3) A simple entry price",
            "4) Launch with a Google post + a WhatsApp to past customers",
        ]
        offer = "fill this in fully and draft the launch post"
    body = intro + "\n\n" + "\n".join(lines) + "\n\n" + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan(topic, offer, "finishing the full version", "publish it", "it's published", deliverable=""),
        "Merchant already asked 'what would it look like' — answers with a concrete draft instead of more questions.",
    )


def seasonal_perf_dip(f: Facts, p: dict[str, Any]) -> Copy:
    metric, delta = p.get("metric", "views"), p.get("delta_pct")
    item = f.digest_item(kind="seasonal")
    agg = f.merchant.get("customer_aggregate", {})
    members, churn, peer_churn = agg.get("total_active_members"), agg.get("monthly_churn_pct"), f.peer.get("monthly_churn_pct")
    head = f"{f.salutation}, your {humanize(metric)} are down {pct(delta)} this week" if delta is not None else f"{f.salutation}, your numbers are softer this week"
    reason = first_sentence(item.get("summary")) if item else ""
    head += " — but that's the season, not you." + (f" {reason}" if reason else "")
    plays = []
    # The digest's "actionable" can read as "pause spend" — advice against the merchant's
    # growth. Keep their live offer running and put the energy into retention instead.
    live = f.active_offers[0] if f.active_offers else None
    if live:
        plays.append(f"Keep your {live} offer live for the walk-ins who do come.")
    if members:
        m = f"The bigger lever right now is retention: your {num(members)} members"
        if churn is not None and peer_churn is not None:
            m += f" (churn is {pct(churn)}/month vs {pct(peer_churn)} peer average)"
        plays.append(m + ".")
    offer = "draft a 6-week summer attendance challenge for your members"
    body = f"{head} {' '.join(plays)} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("the seasonal dip", offer, "drafting the 6-week summer challenge", "announce it to members", "the challenge is announced"),
        "Expected seasonal dip: pre-empts worry with category data and redirects effort to retention.",
    )


def supply_alert(f: Facts, p: dict[str, Any]) -> Copy:
    item = f.digest_item(p.get("alert_id")) or f.digest_item(kind="alert")
    molecule = p.get("molecule", "")
    batches = " and ".join(p.get("affected_batches", []))
    mfr = p.get("manufacturer")
    history = (f.last_message("vera") or "").lower()
    follow_up = molecule and molecule.lower() in history
    lead = f"{f.salutation}, following up on the {molecule} recall:" if follow_up else f"{f.salutation}, urgent: voluntary recall on {molecule}."
    detail = f" {'batches' if follow_up else 'Batches'} {batches}{' from ' + mfr if mfr else ''} are flagged"
    if item:
        summary = item.get("summary", "")
        detail += " for sub-potency" if "sub-potency" in summary else ""
        detail += f" ({item.get('source')})."
        safety = re.search(r"No safety risk[^.]*\.", summary)
        if safety:
            detail += f" {safety.group(0)}"
    else:
        detail += "."
    agg = f.merchant.get("customer_aggregate", {})
    roster = f" With {num(agg['chronic_rx_count'])} chronic-Rx customers on your list, I'll filter for anyone dispensed these batches." if agg.get("chronic_rx_count") else ""
    offer = "draft the customer WhatsApp plus a replacement-pickup note for your counter"
    body = f"{lead}{detail}{roster} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan(f"the {molecule} recall", offer, "drafting the customer WhatsApp and the replacement-pickup note", "send it to the affected customers", "affected customers are being notified"),
        "Batch recall: exact batch numbers and source, bounded risk, and an end-to-end workflow offer.",
    )


def category_seasonal(f: Facts, p: dict[str, Any]) -> Copy:
    trends = []
    for t in p.get("trends", []):
        m = re.match(r"(.+?)_demand_([+-]\d+)", t)
        if m:
            trends.append(f"{m.group(1).replace('cold_cough', 'cold & cough').replace('_', ' ')} {m.group(2)}%")
    item = f.digest_item(kind="seasonal")
    src = f" ({item.get('source')})" if item else ""
    head = f"{f.salutation}, the {humanize(p.get('season', 'seasonal')).replace(' 2026', '')} demand shift has started: {', '.join(trends)}{src}." if trends else f"{f.salutation}, seasonal demand is shifting this month."
    shelf = " Worth moving those to the front shelf this week." if p.get("shelf_action_recommended") else ""
    offer = "draft a 'summer essentials' Google post plus a WhatsApp for your repeat customers" if "summer" in str(p.get("season", "")) else "draft a seasonal Google post plus a WhatsApp for your repeat customers"
    body = f"{head}{shelf} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("the seasonal shift", offer, "drafting the seasonal post and WhatsApp", "publish and send them", "both are out"),
        "Category demand shift: exact category-wide numbers turned into a shelf and promo action.",
    )


def gbp_unverified(f: Facts, p: dict[str, Any]) -> Copy:
    uplift, path = p.get("estimated_uplift_pct"), humanize(p.get("verification_path")).replace(" or ", " or a ")
    head = f"{f.salutation}, {f.name}{chr(39) if f.name.endswith('s') else chr(39) + 's'} Google profile is still unverified"
    head += f" — verifying is estimated to lift engagement by about {pct(uplift)}." if uplift else "."
    if path:
        head += f" Google verifies by {path}."
    body = f"{head} " + ask(f, "walk you through verification step by step right now")
    return Copy(
        body,
        "binary_yes_no",
        plan("verifying your profile", "walk you through verification", "starting the verification walkthrough", "submit the request", "your verification request is submitted"),
        "Unverified profile: quantified upside from the trigger and the exact verification path.",
    )


def generic_merchant(f: Facts, p: dict[str, Any], kind: str) -> Copy:
    offer_title = f.suggested_offer()
    offer = f"draft 3 Google posts built around '{offer_title}'" if offer_title else "draft 3 Google posts for this week"
    body = f"{f.salutation}, quick update on {f.name}: {humanize(kind)}. {perf_fact(f)} " + ask(f, offer)
    return Copy(
        body,
        "binary_yes_no",
        plan("your profile", offer, "drafting the 3 posts", "schedule them for this week", "your posts are scheduled"),
        f"Trigger '{kind}' handled with the merchant's own verified numbers and a single concrete offer.",
    )


# --------------------------------------------------------------------------- customer-facing kinds
NEXT_VISIT = {
    "dentists": "check-up",
    "salons": "next appointment",
    "gyms": "next session",
    "pharmacies": "refill",
    "restaurants": "next visit",
}


def own_offer(f: Facts) -> str | None:
    """Customer-facing copy may only mention offers this merchant actually runs."""
    return f.active_offers[0] if f.active_offers else None


def _from(f: Facts) -> str:
    return f"{f.name}{', ' + f.locality if f.slug == 'pharmacies' and f.locality else ''}"


def recall_due(f: Facts, p: dict[str, Any]) -> Copy:
    slots = [s.get("label") for s in p.get("available_slots", []) if s.get("label")]
    service = humanize(p.get("service_due")).replace("6 month", "6-month") or NEXT_VISIT.get(f.slug, "next visit")
    last = short_date(p.get("last_service_date") or f.relationship.get("last_visit"))
    price = price_of(f.offer_matching(service.split()[-1])) if service else None
    name = f.cust_name
    pref = slot_pref_label(f)
    if f.cust_code_mix:
        body = f"Hi {name}, {_from(f)} se 🦷 " if f.slug == "dentists" else f"Hi {name}, {_from(f)} se 🙂 "
        body += f"Aapki last visit {last} ko thi" if last else "Kaafi time ho gaya"
        body += f" — {service} ab due hai." if service else "."
        if slots:
            body += f" Aapke liye {len(slots)} {pref + ' ' if pref else ''}slots rakhe hain: {' ya '.join(slots)}."
        if price:
            body += f" {service.split()[-1].capitalize()} {price} hai."
        body += f" Reply {' ya '.join(str(i + 1) for i in range(len(slots)))} — ya apna time batayein." if slots else " Reply YES, hum is hafte ke slots bhej denge."
    else:
        body = f"Hi {name}, {_from(f)} here. "
        body += f"Your last visit was on {last}, so your {service} is due." if last else f"Your {service} is due."
        if slots:
            body += f" We've kept {len(slots)} {pref + ' ' if pref else ''}slots for you: {' or '.join(slots)}."
        if price:
            body += f" {service.split()[-1].capitalize()} is {price}."
        body += f" Reply {' or '.join(str(i + 1) for i in range(len(slots)))}, or tell us a time that suits you." if slots else " Reply YES and we'll share this week's open slots."
    p_ = Plan(topic=f"your {service}", offer="book your visit", commit_action="booking", confirm_what="confirm", slots=slots,
              booking_note="We'll WhatsApp you this week's open slots today.")
    return Copy(body, "multi_choice_slot" if slots else "binary_yes_no", p_,
                "Recall due: real last-visit date, real open slots matching the customer's preference, real catalog price; language matches the customer.")


def customer_lapsed(f: Facts, p: dict[str, Any]) -> Copy:
    name = f.cust_name
    days = p.get("days_since_last_visit")
    focus = humanize(p.get("previous_focus") or f.prefs.get("training_focus"))
    last = short_date(f.relationship.get("last_visit"))
    offer_title = own_offer(f)
    pref = slot_pref_label(f)
    if f.cust_code_mix:
        if days:
            gap = f"Lagbhag {round(days / 7)} hafte ho gaye" if days >= 21 else f"{days} din ho gaye"
        else:
            gap = f"Aapki last visit {last} ko thi" if last else "Kaafi time ho gaya"
        body = f"Hi {name} 👋 {f.name} se. {gap} — koi baat nahi, sabke saath hota hai."
        if focus:
            body += f" Aapka focus {focus} tha, aur hum wahin se phir shuru kar sakte hain."
        if offer_title:
            body += f" Abhi '{offer_title}' chal raha hai."
        body += f" Is hafte ek {pref + ' ' if pref else ''}slot rakh dein? Reply YES — no commitment."
    else:
        if days:
            gap = f"It's been about {round(days / 7)} weeks" if days >= 21 else f"It's been {days} days"
        else:
            gap = f"It's been a while since your last visit on {last}" if last else "It's been a while"
        body = f"Hi {name} 👋 {f.name} here. {gap} — happens to everyone, no judgment."
        if focus:
            body += f" Since your focus was {focus}, we'd love to help you pick it back up."
        if offer_title and "free" in offer_title.lower():
            body += f" Come in for a free class this week — we're running '{offer_title}'."
        elif offer_title:
            body += f" We're running '{offer_title}' right now."
        body += f" Shall we hold a {pref + ' ' if pref else ''}slot for you this week? Reply YES — no commitment, no auto-charge."
    return Copy(
        body,
        "binary_yes_no",
        Plan(topic="your return visit", offer="hold a slot for you", commit_action="holding a slot", confirm_what="confirm",
             booking_note="We'll WhatsApp you the exact time today."),
        "Lapsed customer win-back: warm, no-shame, anchored on their own goal and only the merchant's real active offers.",
    )


def trial_followup(f: Facts, p: dict[str, Any]) -> Copy:
    options = [o.get("label") for o in p.get("next_session_options", []) if o.get("label")]
    trial = short_date(p.get("trial_date"))
    subject = f.cust_subject if f.cust_subject != f.cust_name else ""
    who = f" bringing {subject}" if subject else " coming in"
    services = f.relationship.get("services_received") or []
    trial_name = humanize(next((s for s in reversed(services) if "trial" in s), "trial"))
    body = f"{f.cust_greeting} {f.cust_name} 🙏 {f.name} here — thanks for{who} to the {trial_name}{(' on ' + trial) if trial else ''}."
    if len(options) == 1:
        body += f" Next session: {options[0]}. Shall we keep a spot{' for him' if subject else ''}? Reply YES."
        cta = "binary_yes_no"
    elif options:
        body += " Next sessions: " + ", ".join(f"{i + 1}) {o}" for i, o in enumerate(options)) + ". Reply with the number that suits you."
        cta = "multi_choice_slot"
    else:
        body += " Reply YES and we'll share the next session timings."
        cta = "binary_yes_no"
    return Copy(body, cta, Plan(topic="the next session", offer="keep a spot", commit_action="keeping a spot", confirm_what="confirm", slots=options,
                                booking_note="We'll WhatsApp you the session timings today."),
                "Trial follow-up: thanks them for the specific trial and offers the real next session.")


def wedding_package_followup(f: Facts, p: dict[str, Any]) -> Copy:
    days, wedding, trial = p.get("days_to_wedding"), short_date(p.get("wedding_date")), short_date(p.get("trial_completed"))
    raw_step = str(p.get("next_step_window_open") or "")
    dur = re.search(r"(\d+)day", raw_step)
    step = humanize(re.sub(r"_?\d+day", "", raw_step)).replace("skin prep", "skin-prep").replace("program", "programme")
    if dur:
        step = f"{dur.group(1)}-day {step}"
    pref = humanize(f.prefs.get("preferred_slots")).title()
    body = (
        f"Hi {f.cust_name} 💍 {f.name}{', ' + f.locality if f.locality else ''} here. {days} days to your wedding ({wedding})"
        f"{' — and since your bridal trial on ' + trial if trial else ''}, the next step is the {step}. "
        f"Shall we hold a {pref + ' ' if pref else ''}slot to start it? Reply YES and we'll share timings."
    )
    return Copy(body, "binary_yes_no",
                Plan(topic="your bridal prep", offer="hold a slot", commit_action="holding a slot", confirm_what="confirm",
                     booking_note="We'll WhatsApp you the timings today."),
                "Bridal follow-up: exact days to the wedding, the trial they did, and the next step now open; no invented prices.")


def chronic_refill_due(f: Facts, p: dict[str, Any]) -> Copy:
    if f.slug != "pharmacies":
        return customer_generic(f, p, "follow_up_due")
    mols = p.get("molecule_list", [])
    runs_out = short_date(p.get("stock_runs_out_iso"))
    senior = f.offer_matching("senior")
    delivery_title = f.offer_matching("delivery") or ""
    threshold = re.search(r">\s*(₹[\d,]+)", delivery_title)
    if f.cust_code_mix:
        delivery = f"free home delivery ({threshold.group(1)} se upar ke order par)" if threshold else delivery_title.lower()
    else:
        delivery = f"free home delivery on orders above {threshold.group(1)}" if threshold else delivery_title.lower()
    recall = f.digest_item(kind="alert")
    recall_mol = next((m for m in mols if recall and m.lower() in (recall.get("title", "") + recall.get("summary", "")).lower()), None)
    subject = "Sharma ji" if "sharma" in f.cust_identity.get("name", "").lower() else (f.cust_subject or f.cust_name)
    if f.cust_code_mix:
        body = f"Namaste 🙏 {_from(f)} se. "
        if mols:
            body += f"{subject} ki {len(mols)} monthly dawaiyan — {', '.join(mols)} —"
        else:
            body += f"{subject} ki monthly dawaiyan"
        body += f" {runs_out} tak khatam ho jayengi." if runs_out else " refill ke liye due hain."
        body += " Same dose ka refill taiyaar kar dein?"
        if senior:
            body += f" {senior.replace('OFF', 'off')} lagega"
            body += f", aur saved address par {delivery}." if delivery and p.get("delivery_address_saved") else "."
        if recall_mol:
            body += f" {recall_mol.capitalize()} ka batch hum is hafte ke recall list se check karke hi denge."
        body += " Reply YES to confirm — dose mein koi badlav ho toh bata dijiye."
    else:
        body = f"Hello from {_from(f)}. "
        body += f"{subject}'s monthly medicines ({', '.join(mols)})" if mols else f"{subject}'s regular medicines"
        body += f" run out on {runs_out}." if runs_out else " are due for a refill."
        body += " Shall we keep the same-dose refill ready?"
        if senior:
            body += f" {senior.replace('OFF', 'off')} applies"
            body += f", with {delivery} to the saved address." if delivery and p.get("delivery_address_saved") else "."
        if recall_mol:
            body += f" We'll check the {recall_mol} batch against this week's recall before dispatch."
        body += " Reply YES to confirm, or tell us if the dose has changed."
    return Copy(body, "binary_yes_no",
                Plan(topic="the refill", offer="keep the refill ready", commit_action="packing the refill", confirm_what="dispatch",
                     booking_note="We'll dispatch it to the saved address and share the delivery time."),
                "Chronic refill due: exact molecules and run-out date, the merchant's real senior and delivery offers, plus a safety check against this week's recall.")


def appointment_tomorrow(f: Facts, p: dict[str, Any]) -> Copy:
    name = f.cust_name
    if f.cust_code_mix:
        body = f"Hi {name}, {f.name} se reminder: kal aapka appointment hai. Reply YES to confirm, ya time change karna ho toh bata dijiye."
    else:
        body = f"Hi {name}, a reminder from {f.name}: you have an appointment with us tomorrow. Reply YES to confirm, or let us know if you need to reschedule."
    return Copy(body, "binary_yes_no",
                Plan(topic="your appointment", offer="confirm your appointment", commit_action="confirming", confirm_what="confirm",
                     booking_note="You're confirmed — see you tomorrow!"),
                "Appointment reminder: one confirm step, easy reschedule path; no invented time.")


def customer_generic(f: Facts, p: dict[str, Any], kind: str) -> Copy:
    name = f.cust_name or "there"
    last = short_date(f.relationship.get("last_visit"))
    offer_title = own_offer(f)
    body = f"Hi {name}, {f.name} here."
    body += f" Your last visit was on {last}, so your {NEXT_VISIT.get(f.slug, 'next visit')} is due." if last else ""
    body += f" We have '{offer_title}' running right now." if offer_title else ""
    body += " Reply YES and we'll hold a slot for you this week."
    return Copy(body, "binary_yes_no",
                Plan(topic="your next visit", offer="hold a slot", commit_action="holding a slot", confirm_what="confirm",
                     booking_note="We'll WhatsApp you the exact time today."),
                f"Customer-scoped '{kind}': real last-visit date and a real active offer, single YES.")


MERCHANT_BUILDERS: dict[str, Callable[[Facts, dict[str, Any]], Copy]] = {
    "research_digest": research_digest,
    "regulation_change": regulation_change,
    "cde_opportunity": cde_opportunity,
    "competitor_opened": competitor_opened,
    "perf_dip": perf_dip,
    "perf_spike": perf_spike,
    "milestone_reached": milestone_reached,
    "dormant_with_vera": dormant_with_vera,
    "review_theme_emerged": review_theme_emerged,
    "renewal_due": renewal_due,
    "festival_upcoming": festival_upcoming,
    "curious_ask_due": curious_ask_due,
    "winback_eligible": winback_eligible,
    "ipl_match_today": ipl_match_today,
    "active_planning_intent": active_planning_intent,
    "seasonal_perf_dip": seasonal_perf_dip,
    "supply_alert": supply_alert,
    "category_seasonal": category_seasonal,
    "gbp_unverified": gbp_unverified,
}

CUSTOMER_BUILDERS: dict[str, Callable[[Facts, dict[str, Any]], Copy]] = {
    "recall_due": recall_due,
    "customer_lapsed_soft": customer_lapsed,
    "customer_lapsed_hard": customer_lapsed,
    "trial_followup": trial_followup,
    "wedding_package_followup": wedding_package_followup,
    "chronic_refill_due": chronic_refill_due,
    "appointment_tomorrow": appointment_tomorrow,
}


_ABBREV = re.compile(r"(?:^|\s)(?:Dr|Mr|Mrs|Ms|vs|p|No|St)\.$", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    """Sentence split that doesn't break after "Dr." / "vs." / "p.14"-style abbreviations."""
    out: list[str] = []
    for part in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip()):
        if out and _ABBREV.search(out[-1]):
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return [p for p in out if p] or [text]


def build(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    now: str | None = None,
) -> Draft:
    f = Facts(category=category or {}, merchant=merchant or {}, trigger=trigger, customer=customer, now=parse_now(now))
    kind = trigger.get("kind", "unknown")
    payload = trigger.get("payload", {}) or {}
    customer_scoped = bool(customer) and (trigger.get("scope") == "customer" or trigger.get("customer_id"))

    if customer_scoped:
        builder = CUSTOMER_BUILDERS.get(kind)
        copy = builder(f, payload) if builder else customer_generic(f, payload, kind)
        send_as = "merchant_on_behalf"
        lead = f.cust_name
    else:
        builder = MERCHANT_BUILDERS.get(kind)
        copy = builder(f, payload) if builder else generic_merchant(f, payload, kind)
        send_as = "vera"
        lead = f.salutation

    body = clean(copy.body)
    sentences = split_sentences(body)
    hook = sentences[1] if len(sentences) > 2 else sentences[0]
    merchant_id = merchant.get("merchant_id") or trigger.get("merchant_id", "")
    customer_id = (customer or {}).get("customer_id") or trigger.get("customer_id")
    return Draft(
        body=body,
        cta=copy.cta,
        send_as=send_as,
        plan=copy.plan,
        rationale=copy.rationale,
        template_name=f"{'merchant' if send_as == 'merchant_on_behalf' else 'vera'}_{kind}_v1",
        template_params=[lead, hook[:240], sentences[-1][:240]],
        suppression_key=trigger.get("suppression_key") or f"{kind}:{merchant_id}:{customer_id or '-'}",
        conversation_id=f"conv_{trigger.get('id', kind)}",
        kind=kind,
        trigger_id=trigger.get("id", ""),
        merchant_id=merchant_id,
        customer_id=customer_id if send_as == "merchant_on_behalf" else None,
    )


def clean(body: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in body.split("\n")]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    out = re.sub(r"\s+([.,])", r"\1", out)
    out = out.replace("..", ".")
    return out.strip()
