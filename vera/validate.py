"""Checks every outbound body before it is sent."""

from __future__ import annotations

import json
import re
from typing import Any

URL_RE = re.compile(r"(https?://|www\.|\b[\w-]+\.(com|in|org|net|io|co|ly)\b)", re.I)
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
MAX_LEN = 1000


def taboo_terms(category: dict[str, Any] | None) -> list[str]:
    terms = []
    for t in (category or {}).get("voice", {}).get("vocab_taboo", []):
        t = re.sub(r"\(.*?\)", "", t).strip().lower()
        if t:
            terms.append(t)
    return terms


def known_numbers(*sources: Any) -> set[str]:
    """Every number that appears in the given contexts, plus percent forms of fractions."""
    text = " ".join(s if isinstance(s, str) else json.dumps(s, ensure_ascii=False, default=str) for s in sources if s)
    out: set[str] = set()
    for tok in NUMBER_RE.findall(text):
        raw = tok.replace(",", "")
        out.add(raw)
        try:
            v = float(raw)
        except ValueError:
            continue
        out.add(_canon(v))
        if v <= 1.5:  # fractions are quoted as percentages
            out.add(_canon(v * 100))
            out.add(_canon(round(v * 100)))
            out.add(_canon(round(v * 100, 1)))
    # negative fractions lose their sign in text ("-0.5" -> "50%")
    return out


def _canon(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def check(
    body: str,
    category: dict[str, Any] | None = None,
    *,
    allowed_numbers: set[str] | None = None,
    slot_flow: bool = False,
) -> list[str]:
    issues: list[str] = []
    text = (body or "").strip()
    if not text:
        return ["empty body"]
    if len(text) > MAX_LEN:
        issues.append(f"too long ({len(text)} chars)")
    if URL_RE.search(text):
        issues.append("contains a URL")
    low = text.lower()
    for term in taboo_terms(category):
        if term in low:
            issues.append(f"taboo term: {term}")
    if not slot_flow and len(re.findall(r"\breply\b", low)) > 2:
        issues.append("more than one call to action")
    if allowed_numbers is not None:
        # Proposals the merchant is invited to edit are not factual claims; clock times aren't either.
        factual = "\n".join(ln for ln in text.splitlines() if "(suggested)" not in ln.lower())
        factual = re.sub(r"\b\d{1,2}[:.]\d{2}\s*(am|pm)?|\b\d{1,2}\s*(am|pm)\b|\b\d{1,2}[:.]\d{2}[–-]\d{1,2}(am|pm)?", " ", factual, flags=re.I)
        for tok in NUMBER_RE.findall(factual):
            raw = tok.replace(",", "").rstrip(".")
            try:
                v = float(raw)
            except ValueError:
                continue
            if v <= 12 or raw in allowed_numbers or _canon(v) in allowed_numbers:
                continue
            issues.append(f"number not found in context: {tok}")
    return issues


_SALIENT_RE = re.compile(r"(₹\s?)?(\d[\d,]*(?:\.\d+)?)(\s?%)?")


def _salient_numbers(text: str) -> set[str]:
    out = set()
    for m in _SALIENT_RE.finditer(text):
        raw = m.group(2).replace(",", "").rstrip(".")
        try:
            v = float(raw)
        except ValueError:
            continue
        # Small bare counts ("3 posts", "1 Apr") get reworded legitimately; money and percentages don't.
        if v > 12 or m.group(1) or m.group(3):
            out.add(_canon(v))
    return out


def lost_numbers(original: str, rewrite: str) -> list[str]:
    """Specific figures from the verified draft that a rewrite dropped (specificity must not regress)."""
    return sorted(_salient_numbers(original) - _salient_numbers(rewrite))
