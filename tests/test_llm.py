import asyncio

import httpx
import pytest

from vera.composer import Composer
from vera.llm import GeminiClient, LLMUnavailable, parse_json_object, pick_flash_lite
from vera.prompts import make_rewriter


class FakeClient:
    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, 0

    async def chat_json(self, system, user, max_tokens=900):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.reply


def ctx(dataset, tid):
    t = dataset["triggers"][tid]
    m = dataset["merchants"][t["merchant_id"]]
    return dataset["categories"][m["category_slug"]], m, t, dataset["customers"].get(t.get("customer_id"))


def compose(dataset, tid, client):
    composer = Composer(rewriter=make_rewriter(client), timeout_s=2)
    return asyncio.run(composer.compose(*ctx(dataset, tid)))


def test_pick_flash_lite_prefers_newest_stable():
    ids = ["models/gemini-2.5-flash", "models/gemini-2.5-flash-lite", "models/gemini-3.1-flash-lite",
           "models/gemini-3.5-flash-lite-preview-09-2026", "models/gemini-3.1-flash-lite-tts", "models/embedding-001"]
    assert pick_flash_lite(ids) == "gemini-3.1-flash-lite"
    assert pick_flash_lite(["models/gemini-9-flash-lite-preview"]) == "gemini-9-flash-lite-preview"
    assert pick_flash_lite(["models/gemini-2.5-pro"]) is None


def test_parse_json_object_handles_fences():
    assert parse_json_object('```json\n{"body": "hi"}\n```') == {"body": "hi"}
    with pytest.raises(LLMUnavailable):
        parse_json_object("no json here")


def test_valid_rewrite_is_used(dataset):
    body = ("Dr. Meera — JIDA Oct 2026, p.14: a 2,100-patient trial found 3-month fluoride varnish recall cut caries "
            "recurrence 38% vs 6-month in high-risk adults. That's your 124 high-risk patients. Want the 2-minute summary "
            "plus a patient WhatsApp you can forward? Reply YES.")
    d = compose(dataset, "trg_001_research_digest_dentists", FakeClient({"body": body, "rationale": "digest"}))
    assert d.source == "llm" and d.body == body


def test_rewrite_with_invented_number_is_rejected(dataset):
    body = "Dr. Meera, 9,431 patients searched for you this week. Reply YES."
    d = compose(dataset, "trg_001_research_digest_dentists", FakeClient({"body": body}))
    assert d.source == "template"


def test_rewrite_that_drops_the_cta_is_rejected(dataset):
    d = compose(dataset, "trg_001_research_digest_dentists", FakeClient({"body": "JIDA Oct 2026 p.14 is out. 38% better."}))
    assert d.source == "template"


def test_slot_rewrite_must_keep_both_slots(dataset):
    d = compose(dataset, "trg_003_recall_due_priya", FakeClient({"body": "Hi Priya, Wed 5 Nov, 6pm works? Reply 1."}))
    assert d.source == "template"


def test_llm_failure_keeps_template(dataset):
    d = compose(dataset, "trg_010_ipl_match_delhi", FakeClient(exc=LLMUnavailable("429")))
    assert d.source == "template" and "DC vs MI" in d.body


def test_compose_is_cached(dataset):
    client = FakeClient({"body": "x"})
    composer = Composer(rewriter=make_rewriter(client), timeout_s=2)
    c, m, t, cu = ctx(dataset, "trg_012_milestone_mylari")
    a = asyncio.run(composer.compose(c, m, t, cu, cache_key=("k",)))
    b = asyncio.run(composer.compose(c, m, t, cu, cache_key=("k",)))
    assert a is b and client.calls == 1


def test_gemini_client_429_triggers_cooldown():
    calls = []

    def handler(request: httpx.Request):
        calls.append(request.url.path)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "models/gemini-2.5-flash-lite"}]})
        return httpx.Response(429, headers={"retry-after": "30"}, json={"error": "quota"})

    async def run():
        client = GeminiClient(api_key="k", base_url="https://example.test/v1beta/openai/", rpm=10)
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(LLMUnavailable):
            await client.chat_json("s", "u")
        with pytest.raises(LLMUnavailable, match="cooling down"):
            await client.chat_json("s", "u")
        assert client.model == "gemini-2.5-flash-lite"
        await client.aclose()

    asyncio.run(run())
    assert sum(p.endswith("chat/completions") for p in calls) == 1


def test_gemini_client_parses_success():
    def handler(request: httpx.Request):
        assert request.headers["authorization"] == "Bearer k"
        body = request.read().decode()
        assert '"temperature": 0' in body or '"temperature":0' in body
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"body": "ok", "rationale": "r"}'}}]})

    async def run():
        client = GeminiClient(api_key="k", base_url="https://example.test/", model="gemini-test-flash-lite")
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        out = await client.chat_json("s", "u")
        await client.aclose()
        return out

    assert asyncio.run(run()) == {"body": "ok", "rationale": "r"}


def test_gemini_client_retries_transient_503():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"body": "ok"}'}}]})

    async def run():
        client = GeminiClient(api_key="k", base_url="https://x/", model="m", retries=2)
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            return await client.chat_json("s", "u")
        finally:
            await client.aclose()

    assert asyncio.run(run()) == {"body": "ok"}
    assert len(calls) == 3


def test_gemini_client_gives_up_after_retries():
    def handler(request):
        return httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}})

    async def run():
        client = GeminiClient(api_key="k", base_url="https://x/", model="m", retries=1)
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            await client.chat_json("s", "u")
        finally:
            await client.aclose()

    with pytest.raises(LLMUnavailable, match="503"):
        asyncio.run(run())


def test_rewrite_that_drops_a_figure_is_rejected():
    from vera.validate import lost_numbers

    t = "2,189 people viewed your profile and 26 called. Views are down 8% this week. Reply YES."
    assert lost_numbers(t, "2,189 logon ne profile dekha, 26 calls aaye, views thode down hain. Reply YES.") == ["8"]
    assert lost_numbers(t, "Views are down 8% this week: 2189 viewed, 26 called. Reply YES.") == []
    assert lost_numbers("Last visit 1 Apr, 3 posts.", "Last visit in April.") == []
