import pytest

from vera.classify import Intent, classify
from vera.language import detect
from vera.replies import is_qualifying

AUTO = "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."
MID = "m_001_drmeera_dentist_delhi"


def reply(client, conv, message, turn=2, merchant_id=MID, customer_id=None):
    r = client.post(
        "/v1/reply",
        json={
            "conversation_id": conv,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "from_role": "customer" if customer_id else "merchant",
            "message": message,
            "received_at": "2026-04-26T10:42:00Z",
            "turn_number": turn,
        },
    )
    assert r.status_code == 200
    return r.json()


@pytest.mark.parametrize(
    "text,intent",
    [
        (AUTO, Intent.AUTO_REPLY),
        ("Aapki jaankari ke liye bahut-bahut shukriya. Main aapki yeh sabhi baatein team tak pahuncha deti hoon.", Intent.AUTO_REPLY),
        ("Not interested. Stop messaging me.", Intent.OPT_OUT),
        ("Stop messaging me. This is useless spam.", Intent.OPT_OUT),
        ("Why are you bothering me. This is useless.", Intent.HOSTILE),
        ("Btw can you also help me with my GST filing this month?", Intent.OFF_TOPIC),
        ("Ok lets do it. Whats next?", Intent.COMMIT),
        ("Mujhe magicpin judrna hai.", Intent.COMMIT),
        ("Yes please send the abstract. Also draft the patient WhatsApp.", Intent.COMMIT),
        ("Busy right now, message me tomorrow", Intent.LATER),
        ("no", Intent.DECLINE),
        ("How much does the Pro plan cost?", Intent.QUESTION),
        ("thanks", Intent.ACK),
    ],
)
def test_classify(text, intent):
    assert classify(text).intent == intent


def test_language_detection():
    assert detect("Haan ji, kar do") == "hi-en"
    assert detect("Mujhe magicpin judrna hai") == "hi-en"
    assert detect("Yes please send the abstract") == "en"
    assert detect("हाँ भेज दो") == "hi"


def test_auto_reply_hell_across_fresh_conversation_ids(client):
    """The local judge sends each auto-reply on a new conversation_id."""
    actions = [reply(client, f"conv_auto_{i}", "Thank you for contacting us! Our team will respond shortly.")["action"] for i in range(1, 5)]
    assert actions[0] == "send"
    assert actions[1] == "wait"
    assert actions[2] == "end"


def test_auto_reply_same_conversation(client):
    seq = [reply(client, "conv_a", AUTO, turn=t) for t in (2, 3, 4)]
    assert [s["action"] for s in seq] == ["send", "wait", "end"]
    assert "auto-reply" in seq[0]["body"].lower()


def test_intent_transition_switches_to_action(loaded_client):
    r = reply(loaded_client, "conv_intent_1", "Ok lets do it. Whats next?")
    assert r["action"] == "send"
    body = r["body"].lower()
    assert any(w in body for w in ["done", "sending", "draft", "here", "confirm", "proceed", "next"])
    assert not is_qualifying(body)


def test_hindi_join_intent_goes_to_action(loaded_client):
    r = reply(loaded_client, "conv_join", "Mujhe magicpin judrna hai.")
    assert r["action"] == "send" and not is_qualifying(r["body"])
    assert r["body"].startswith("Ho gaya")


def test_hostile_opt_out_ends(client):
    assert reply(client, "conv_hostile", "Stop messaging me. This is useless spam.")["action"] == "end"


def test_hostile_then_off_topic_stays_polite(client):
    first = reply(client, "conv_h2", "Why are you bothering me. This is useless.")
    assert first["action"] == "send" and "won't message again" in first["body"]
    second = reply(client, "conv_h2", "can you also help me file my GST return?", turn=3)
    assert second["action"] == "send" and "CA" in second["body"]


def test_off_topic_redirects(client):
    r = reply(client, "conv_ot", "Btw can you also help me with my GST filing this month?")
    assert r["action"] == "send" and "CA" in r["body"]


def test_later_waits(client):
    r = reply(client, "conv_later", "busy now, tomorrow please")
    assert r == {"action": "wait", "wait_seconds": 86400, "rationale": r["rationale"]}


def test_never_repeats_a_body(client):
    a = reply(client, "conv_rep", "hmm")
    b = reply(client, "conv_rep", "hmm ok", turn=3)
    assert a.get("body") != b.get("body")


def test_reply_on_ended_conversation_with_opt_out_stays_ended(client):
    reply(client, "conv_end", "not interested")
    assert reply(client, "conv_end", "stop", turn=3)["action"] == "end"
