"""Versioned in-memory store for the four context scopes."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

SCOPES = ("category", "merchant", "customer", "trigger")


@dataclass
class Entry:
    version: int
    payload: dict[str, Any]


class PutResult:
    ACCEPTED = "accepted"
    STALE = "stale"


class ContextStore:
    """Holds the latest version of every pushed context.

    A push is accepted only when its version is strictly higher than the stored one,
    so re-pushing the same version is a no-op that reports the current version.
    """

    def __init__(self) -> None:
        self._data: dict[str, dict[str, Entry]] = {s: {} for s in SCOPES}
        self._lock = threading.Lock()

    def put(self, scope: str, context_id: str, version: int, payload: dict[str, Any]) -> tuple[str, int]:
        if scope not in SCOPES:
            raise ValueError(f"invalid scope {scope!r}")
        with self._lock:
            current = self._data[scope].get(context_id)
            if current is not None and current.version >= version:
                return PutResult.STALE, current.version
            self._data[scope][context_id] = Entry(version=version, payload=payload)
            return PutResult.ACCEPTED, version

    def get(self, scope: str, context_id: str | None) -> dict[str, Any] | None:
        if not context_id:
            return None
        entry = self._data.get(scope, {}).get(context_id)
        return entry.payload if entry else None

    def version(self, scope: str, context_id: str | None) -> int:
        if not context_id:
            return 0
        entry = self._data.get(scope, {}).get(context_id)
        return entry.version if entry else 0

    def ids(self, scope: str) -> list[str]:
        return list(self._data.get(scope, {}))

    def counts(self) -> dict[str, int]:
        return {s: len(self._data[s]) for s in SCOPES}

    def clear(self) -> None:
        with self._lock:
            for s in SCOPES:
                self._data[s].clear()
