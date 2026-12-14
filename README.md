# mpin — Vera merchant-engagement bot

A Python/FastAPI bot for the magicpin Vera challenge. It takes the four contexts (category, merchant, trigger, optional customer), decides what to send, writes the WhatsApp message, and handles the merchant's or customer's replies.

**Live:** https://web-production-54b1fa23.up.railway.app (endpoints under `/v1/*`)

## Approach

**Templates first, LLM second.** Each trigger kind (`research_digest`, `perf_dip`, `recall_due`, `active_planning_intent`, …) has its own builder in `vera/templates.py`. The builders work from a fact sheet (`vera/facts.py`) that pulls in the merchant's real numbers, offers, peer stats, review themes, conversation history and the customer's language. That gives a specific, grounded draft every time, even with no network.

If a `GEMINI_API_KEY` is set, Gemini Flash-Lite (free tier) rewrites each draft for tone and flow. A rewrite is used only if it:
- uses no number that isn't in the contexts;
- uses no taboo words, URLs or extra asks;
- keeps the call to action (YES/CONFIRM or every booking slot);
- keeps every figure the template used, so a rewrite can't make a message less specific.

Otherwise the template stands. Timeouts, 429s and Gemini overloads (5xx, retried briefly) fall back the same way, so the bot never misses the judge's deadline.

**Replies** (`vera/replies.py`) run through a rule-based classifier (`vera/classify.py`):

| Inbound message | What the bot does |
|---|---|
| Auto-reply | Flags it once, waits, then ends. Counted per sender across conversations. |
| Opt-out or hostile | Ends at once and never messages that sender again. |
| Off-topic (GST, legal) | Redirects politely. |
| "Later" | Waits. |
| Yes / commit | Moves straight to action ("Done — drafting…  Reply CONFIRM"), with no more questions. |
| Slot pick | Books the slot. |

The reply follows the language the person writes in (English / Hinglish).

**Tick** (`vera/tick.py`):
- One message per recipient per tick.
- Skips triggers already sent and suppression keys already used.
- Respects customer consent (`reminder_opt_in`).
- Orders triggers by urgency.
- Rewrites run in parallel under a 9s budget. When a trigger is pushed, its rewrite starts in the background, so most ticks are served from the cache.

## Tradeoffs

- **Free LLM, small model.** Flash-Lite is fast and free (about 15 requests/minute), but it is weaker than paid models. The templates carry the quality, and the LLM only polishes.
- **Strict number check.** It can reject a good rewrite that rounds a figure. Losing some polish is better than inventing a statistic.
- **In-memory state.** Run a single worker. A restart loses context, and the judge re-pushes it anyway.
- **Same-version context push returns 409**, matching the reference skeleton.
- **Restraint over volume.** One message per merchant per tick; held triggers go out on a later tick.

## What additional context would have helped most

1. **Real merchant replies, labelled** (engaged / auto-reply / opt-out / curveball). The reply classifier is hand-written rules; a few hundred real Hinglish replies would tune it far better.
2. **Outcome data per message type and category**: which triggers actually got replies or bookings. The bot ranks triggers by urgency only; reply rates would let it pick the message most likely to land.
3. **The approved WhatsApp template list.** The bot invents template names and parameters for the first outbound message; the real approved set would make those exact.
4. **Locality-level peer benchmarks and competitor details.** Most comparisons fall back to category-wide averages, which is less persuasive than "clinics within 2 km".
5. **One definitive timing spec.** The docs give 30s, 15s and 10s limits for tick/reply; the bot budgets 9s to be safe, which leaves the LLM less time than it could have.

## Run

```bash
uv venv && uv pip install -r requirements-dev.txt     # or: python -m venv .venv && pip install -r requirements-dev.txt
cp .env.example .env                                  # add GEMINI_API_KEY (optional)
uvicorn bot:app --host 0.0.0.0 --port 8080 --env-file .env
pytest                                                # no network needed
python scripts/smoke.py http://localhost:8080         # end-to-end check against a running server
```

Get a free key at <https://aistudio.google.com/apikey>. Without one, the bot runs on templates only (`/v1/metadata` reports `rules+templates`).

### Submission file

```bash
python scripts/make_submission.py        # expands the dataset (fixed seed) → submission.jsonl
```

### Deploy

The judge needs a public HTTPS URL that stays up for the whole test window.

- **Docker / Railway / Fly.io / Render:**
  - The `Dockerfile` and `railway.toml` run `python bot.py`, which serves one worker on `$PORT`.
  - Set `GEMINI_API_KEY` as a secret.
  - Keep one instance always on (no scale-to-zero), because state is in memory.
- **Quick tunnel from a laptop:** `cloudflared tunnel --url http://localhost:8080`

### Library API

```python
from bot import compose                       # compose(category, merchant, trigger, customer=None) -> dict
from conversation_handlers import respond     # respond(state, message) -> {"action": "send"|"wait"|"end", ...}
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/context` | Push a versioned context (`category`, `merchant`, `customer`, `trigger`). Returns 409 on a stale version. |
| POST | `/v1/tick` | Returns the messages to send now. |
| POST | `/v1/reply` | Handles an inbound message: `send`, `wait` or `end`. |
| GET | `/v1/healthz` | Liveness and context counts. |
| GET | `/v1/metadata` | Team and model info. |
| POST | `/v1/teardown` | Clears all state. |
