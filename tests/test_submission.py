"""The 30 canonical test pairs (expanded dataset) all compose into valid, distinct messages."""

import asyncio
import json

import pytest

from scripts.make_submission import build_lines, expand
from vera.validate import check, known_numbers


@pytest.fixture(scope="module")
def expanded(tmp_path_factory):
    return expand(tmp_path_factory.mktemp("expanded"))


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _no_llm():
    from dataclasses import replace

    from vera.config import settings

    return replace(settings, use_llm=False, llm_api_key="")


def test_thirty_pairs_compose_and_validate(expanded, monkeypatch_module):
    import scripts.make_submission as sub

    monkeypatch_module.setattr(sub, "settings", _no_llm())
    lines = asyncio.run(build_lines(expanded))
    assert len(lines) == 30
    assert [l["test_id"] for l in lines] == [p["test_id"] for p in expanded["pairs"]]

    for line, pair in zip(lines, expanded["pairs"]):
        trigger = expanded["triggers"][pair["trigger_id"]]
        merchant = expanded["merchants"][pair["merchant_id"]]
        category = expanded["categories"][merchant["category_slug"]]
        customer = expanded["customers"].get(pair.get("customer_id")) if pair.get("customer_id") else None
        assert set(line) == {"test_id", "body", "cta", "send_as", "suppression_key", "rationale"}
        assert line["send_as"] == ("merchant_on_behalf" if customer else "vera"), line
        allowed = known_numbers(category, merchant, trigger, customer)
        issues = check(line["body"], category, allowed_numbers=allowed, slot_flow=line["cta"] == "multi_choice_slot")
        assert issues == [], (line["test_id"], issues, line["body"])
        json.dumps(line, ensure_ascii=False)

    assert len({l["body"] for l in lines}) == 30
