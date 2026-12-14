"""Lightweight per-message language detection (English vs Hindi-English code-mix)."""

from __future__ import annotations

import re

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_WORD = re.compile(r"[a-z']+")

# Common romanised Hindi function words / verbs. Kept deliberately to words that are
# rarely English so that a plain English reply is not misread as code-mix.
_HINGLISH = {
    "hai", "hain", "nahi", "nahin", "nai", "kya", "karo", "kardo", "karna", "karni", "haan", "haa",
    "aap", "aapka", "aapke", "aapki", "apka", "apke", "mujhe", "mera", "meri", "mere", "chahiye",
    "hoon", "hun", "bhi", "toh", "kaise", "kitna", "kitne", "kab", "theek", "thik", "accha", "acha",
    "achha", "ji", "bhai", "bhejo", "bhej", "batao", "abhi", "kal", "baad", "mein", "wala", "wali",
    "yeh", "woh", "sab", "kuch", "bahut", "shukriya", "dhanyavad", "namaste", "chalo", "lekin",
    "aur", "hum", "humko", "hamara", "hamari", "jaldi", "dekho", "dekhte", "samajh", "judna",
    "jodna", "milega", "milegi", "kijiye", "dijiye", "raha", "rahi", "rahe", "tha", "thi",
}

HI_EN = "hi-en"
EN = "en"
HI = "hi"


def detect(text: str) -> str:
    """Return 'hi' (Devanagari), 'hi-en' (romanised code-mix) or 'en'."""
    if not text:
        return EN
    if _DEVANAGARI.search(text):
        return HI
    words = _WORD.findall(text.lower())
    if not words:
        return EN
    hits = sum(1 for w in words if w in _HINGLISH)
    if hits >= 2 or (hits == 1 and len(words) <= 4):
        return HI_EN
    return EN


def prefers_code_mix(language_pref: str | None, languages: list[str] | None = None) -> bool:
    """Whether a customer/merchant language preference calls for Hindi-English copy."""
    pref = (language_pref or "").lower()
    if pref in {"hi", "hindi"} or pref.startswith("hi-") or pref.startswith("hi "):
        return True
    if not pref and languages:
        return "hi" in [l.lower() for l in languages]
    return False
