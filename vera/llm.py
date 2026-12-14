"""Minimal async client for Gemini's OpenAI-compatible chat endpoint (free tier).

Designed around free-tier limits: a client-side requests-per-minute limiter, a
cooldown after any 429, temperature 0, and automatic selection of the newest stable
Flash-Lite model so a renamed model never takes the bot down.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

import httpx

log = logging.getLogger("vera.llm")


class LLMUnavailable(Exception):
    """Raised when the LLM cannot be used right now (no key, cooling down, errors)."""


class RateLimiter:
    """At most `rpm` acquisitions in any rolling 60-second window."""

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, rpm)
        self._stamps: list[float] = []
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                self._stamps = [t for t in self._stamps if now - t < 60]
                if len(self._stamps) < self.rpm:
                    self._stamps.append(now)
                    return
                wait = 60 - (now - self._stamps[0]) + 0.05
            await asyncio.sleep(wait)


def _version_key(model_id: str) -> tuple:
    nums = [int(n) for n in re.findall(r"\d+", model_id.split("flash")[0])]
    return tuple(nums) or (0,)


def pick_flash_lite(model_ids: list[str]) -> str | None:
    """Newest stable 'flash-lite' text model; previews only if nothing stable exists."""
    ids = [m.split("/", 1)[-1] for m in model_ids]
    lite = [m for m in ids if "flash-lite" in m and not re.search(r"tts|image|audio|live|embed|vision", m)]
    stable = [m for m in lite if not re.search(r"preview|exp|\d{2}-\d{2}", m)]
    pool = stable or lite
    if not pool:
        return None
    # Prefer the bare model name over dated/"-latest" variants at the same version.
    return sorted(pool, key=lambda m: (_version_key(m), "latest" not in m, -len(m)))[-1]


class GeminiClient:
    FALLBACK_MODEL = "gemini-2.5-flash-lite"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "auto",
        rpm: int = 14,
        timeout_s: float = 8.0,
        reasoning_effort: str = "",
        retries: int = 2,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") + "/"
        self._model = None if model in ("", "auto") else model
        self.limiter = RateLimiter(rpm)
        self.timeout_s = timeout_s
        self.reasoning_effort = reasoning_effort
        self.retries = max(0, retries)  # for transient 5xx ("model overloaded") only
        self._cooldown_until = 0.0
        self._json_mode = True
        self._model_lock = asyncio.Lock()
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=4.0))

    @property
    def model(self) -> str:
        return self._model or self.FALLBACK_MODEL

    async def resolve_model(self) -> str:
        if self._model:
            return self._model
        async with self._model_lock:
            if self._model:
                return self._model
            try:
                r = await self._http.get(self.base_url + "models", headers=self._headers())
                r.raise_for_status()
                ids = [m.get("id", "") for m in r.json().get("data", [])]
                chosen = pick_flash_lite(ids)
            except Exception as exc:  # noqa: BLE001
                log.warning("model discovery failed (%s); using %s", exc, self.FALLBACK_MODEL)
                chosen = None
            self._model = chosen or self.FALLBACK_MODEL
            log.info("using model %s", self._model)
            return self._model

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    async def chat_json(self, system: str, user: str, max_tokens: int = 900) -> dict[str, Any]:
        """One chat completion that must return a JSON object."""
        if time.monotonic() < self._cooldown_until:
            raise LLMUnavailable("rate-limited; cooling down")
        model = await self.resolve_model()
        await self.limiter.acquire()
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self._json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        r = await self._post_with_retry(payload)
        if r.status_code == 429:
            retry = r.headers.get("retry-after")
            self._cooldown_until = time.monotonic() + (float(retry) if retry and retry.isdigit() else 60)
            raise LLMUnavailable("429 from provider")
        if r.status_code == 400 and self._json_mode and "response_format" in r.text:
            self._json_mode = False  # provider/model without JSON mode: retry once in plain mode
            return await self.chat_json(system, user, max_tokens)
        if r.status_code == 404 and self._model and self._model != self.FALLBACK_MODEL:
            log.warning("model %s not found; falling back to %s", self._model, self.FALLBACK_MODEL)
            self._model = self.FALLBACK_MODEL
            raise LLMUnavailable("model not found")
        if r.status_code >= 400:
            raise LLMUnavailable(f"HTTP {r.status_code}: {r.text[:200]}")
        try:
            content = r.json()["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMUnavailable(f"unexpected response shape: {exc}") from exc
        return parse_json_object(content)

    async def _post_with_retry(self, payload: dict[str, Any]) -> httpx.Response:
        """POST, retrying transient overload (500/502/503/504) with a short backoff.

        Callers wrap this in their own deadline, so on the live path a slow retry just
        means the template wins; offline (submission generation) the retries pay off.
        """
        for attempt in range(self.retries + 1):
            try:
                r = await self._http.post(self.base_url + "chat/completions", headers=self._headers(), json=payload)
            except httpx.HTTPError as exc:
                if attempt == self.retries:
                    raise LLMUnavailable(f"network error: {exc}") from exc
            else:
                if r.status_code not in (500, 502, 503, 504) or attempt == self.retries:
                    return r
                log.info("LLM %s (attempt %d); retrying", r.status_code, attempt + 1)
            await asyncio.sleep(0.75 * 2**attempt)
            await self.limiter.acquire()  # a retry is still a request against the quota
        raise AssertionError("unreachable")

    async def aclose(self) -> None:
        await self._http.aclose()


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            raise LLMUnavailable("no JSON object in response")
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise LLMUnavailable(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMUnavailable("JSON is not an object")
    return data
