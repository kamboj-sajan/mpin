"""HTTP surface the judge harness talks to (see challenge-testing-brief §2)."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .composer import Composer
from .config import settings
from .conversations import ConversationBook
from .replies import ReplyEngine
from .store import SCOPES, ContextStore, PutResult
from .tick import TickEngine


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ContextPush(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str | None = None


class TickRequest(BaseModel):
    now: str | None = None
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str = "merchant"
    message: str = ""
    received_at: str | None = None
    turn_number: int | None = None


class BotState:
    """Everything the bot remembers between calls; wiped on /v1/teardown."""

    def __init__(self) -> None:
        self.started = time.time()
        self.store = ContextStore()
        self.book = ConversationBook()
        self.composer = Composer(timeout_s=settings.llm_timeout_s)
        self.ticks = TickEngine(self.store, self.book, self.composer, budget_s=settings.request_budget_s)
        self.replies = ReplyEngine(self.store, self.book)
        self._ack = 0

    def next_ack(self, context_id: str, version: int) -> str:
        self._ack += 1
        return f"ack_{context_id}_v{version}_{self._ack}"

    def reset(self) -> None:
        self.store.clear()
        self.book.clear()
        self.composer.clear()


def create_app() -> FastAPI:
    app = FastAPI(title="Vera", version=__version__)
    state = BotState()
    app.state.bot = state

    @app.exception_handler(RequestValidationError)
    async def _bad_request(request: Request, exc: RequestValidationError):
        reason = "invalid_payload" if request.url.path.endswith("/context") else "invalid_request"
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": reason, "details": str(exc.errors())[:500]},
        )

    @app.get("/v1/healthz")
    async def healthz():
        return {
            "status": "ok",
            "uptime_seconds": int(time.time() - state.started),
            "contexts_loaded": state.store.counts(),
        }

    @app.get("/v1/metadata")
    async def metadata():
        return {
            "team_name": settings.team_name,
            "team_members": list(settings.team_members),
            "model": settings.model if settings.use_llm else "rules+templates",
            "approach": (
                "Rule-based reply router (auto-reply, intent, opt-out, off-topic) plus a "
                "per-trigger-kind composer: LLM with structured output over a verified fact "
                "sheet, validated against the contexts, with deterministic templates as fallback"
            ),
            "contact_email": settings.contact_email,
            "version": __version__,
            "submitted_at": settings.submitted_at or _utc_now_iso(),
        }

    @app.post("/v1/context")
    async def push_context(body: ContextPush):
        if body.scope not in SCOPES:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_scope",
                    "details": f"scope must be one of {list(SCOPES)}",
                },
            )
        result, current = state.store.put(body.scope, body.context_id, body.version, body.payload)
        if result == PutResult.STALE:
            return JSONResponse(
                status_code=409,
                content={"accepted": False, "reason": "stale_version", "current_version": current},
            )
        return {
            "accepted": True,
            "ack_id": state.next_ack(body.context_id, body.version),
            "stored_at": _utc_now_iso(),
        }

    @app.post("/v1/tick")
    async def tick(body: TickRequest):
        return {"actions": await state.ticks.run(body.now, body.available_triggers)}

    @app.post("/v1/reply")
    async def reply(body: ReplyRequest):
        return await state.replies.handle(
            body.conversation_id,
            body.message,
            merchant_id=body.merchant_id,
            customer_id=body.customer_id,
            from_role=body.from_role,
        )

    @app.post("/v1/teardown")
    async def teardown():
        state.reset()
        return {"status": "ok", "wiped": True}

    return app


app = create_app()
