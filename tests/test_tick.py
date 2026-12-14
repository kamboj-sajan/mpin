from vera.replies import is_qualifying
from vera.validate import check, known_numbers

REQUIRED = {"conversation_id", "merchant_id", "customer_id", "send_as", "trigger_id", "template_name",
            "template_params", "body", "cta", "suppression_key", "rationale"}


def tick(client, triggers, now="2026-04-26T10:30:00Z"):
    r = client.post("/v1/tick", json={"now": now, "available_triggers": triggers})
    assert r.status_code == 200
    return r.json()["actions"]


def test_empty_tick(client):
    assert tick(client, []) == []


def test_every_seed_trigger_yields_a_valid_action(loaded_client, dataset):
    sent = {}
    for tid in dataset["triggers"]:
        for action in tick(loaded_client, [tid]):
            sent[action["trigger_id"]] = action
    # c_015 (walk-in, no opt-in) has no trigger, so every seed trigger should produce a message
    assert set(sent) == set(dataset["triggers"])
    for tid, a in sent.items():
        assert REQUIRED <= set(a), tid
        trig = dataset["triggers"][tid]
        merchant = dataset["merchants"][trig["merchant_id"]]
        category = dataset["categories"][merchant["category_slug"]]
        customer = dataset["customers"].get(trig.get("customer_id"))
        allowed = known_numbers(category, merchant, trig, customer)
        assert check(a["body"], category, allowed_numbers=allowed, slot_flow=a["cta"] == "multi_choice_slot") == [], (tid, a["body"])
        assert a["send_as"] == ("merchant_on_behalf" if trig.get("customer_id") else "vera")


def test_trigger_is_not_sent_twice(loaded_client):
    assert len(tick(loaded_client, ["trg_001_research_digest_dentists"])) == 1
    assert tick(loaded_client, ["trg_001_research_digest_dentists"]) == []


def test_one_message_per_merchant_per_tick(loaded_client):
    meera = ["trg_001_research_digest_dentists", "trg_002_compliance_dci_radiograph", "trg_023_competitor_opened_dentist"]
    actions = tick(loaded_client, meera)
    assert len(actions) == 1
    assert actions[0]["trigger_id"] == "trg_002_compliance_dci_radiograph"  # highest urgency first
    assert len(tick(loaded_client, meera)) == 1  # the rest go out on later ticks


def test_unknown_trigger_is_ignored(loaded_client):
    assert tick(loaded_client, ["trg_does_not_exist"]) == []


def test_customer_without_opt_in_is_not_messaged(loaded_client):
    trigger = {"id": "trg_x", "scope": "customer", "kind": "recall_due", "source": "internal",
               "merchant_id": "m_010_sunrisepharm_pharmacy_lucknow", "customer_id": "c_015_anonymous_for_m010",
               "payload": {}, "urgency": 3, "suppression_key": "x", "expires_at": "2026-12-31T00:00:00Z"}
    loaded_client.post("/v1/context", json={"scope": "trigger", "context_id": "trg_x", "version": 1, "payload": trigger})
    assert tick(loaded_client, ["trg_x"]) == []


def test_reply_continues_the_opened_conversation(loaded_client):
    action = tick(loaded_client, ["trg_001_research_digest_dentists"])[0]
    r = loaded_client.post("/v1/reply", json={
        "conversation_id": action["conversation_id"], "merchant_id": action["merchant_id"],
        "from_role": "merchant", "message": "Yes please send it", "received_at": "2026-04-26T10:45:00Z", "turn_number": 2,
    }).json()
    assert r["action"] == "send" and "summary" in r["body"] and not is_qualifying(r["body"])


def test_customer_slot_pick_books(loaded_client):
    action = tick(loaded_client, ["trg_003_recall_due_priya"])[0]
    assert action["cta"] == "multi_choice_slot"
    r = loaded_client.post("/v1/reply", json={
        "conversation_id": action["conversation_id"], "merchant_id": action["merchant_id"],
        "customer_id": action["customer_id"], "from_role": "customer", "message": "2",
        "received_at": "2026-04-26T11:00:00Z", "turn_number": 2,
    }).json()
    assert r["action"] == "send" and "Thu 6 Nov, 5pm" in r["body"]


def test_validator_flags_urls_and_taboo(dataset):
    cat = dataset["categories"]["dentists"]
    assert "contains a URL" in check("See https://x.com", cat)
    assert any("taboo" in i for i in check("Guaranteed results!", cat))
    assert any("number not found" in i for i in check("Your 9,999 patients", cat, allowed_numbers={"540"}))


def test_template_params_survive_abbreviations(loaded_client):
    action = tick(loaded_client, ["trg_001_research_digest_dentists"])[0]
    lead, hook, close = action["template_params"]
    assert lead == "Dr. Meera"
    assert not hook.startswith("Meera,")  # "Dr." must not end a sentence
    assert close.endswith("kar dijiye.") or "YES" in close


def test_hinglish_commit_reads_cleanly(loaded_client):
    action = tick(loaded_client, ["trg_001_research_digest_dentists"])[0]
    r = loaded_client.post("/v1/reply", json={
        "conversation_id": action["conversation_id"], "merchant_id": action["merchant_id"],
        "from_role": "merchant", "message": "haan bhej do", "received_at": "2026-04-26T10:45:00Z", "turn_number": 2,
    }).json()
    assert r["body"].startswith("Ho gaya! ") and r["body"][len("Ho gaya! ")].isupper(), r["body"]
