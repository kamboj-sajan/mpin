def test_healthz_starts_empty(client):
    r = client.get("/v1/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["contexts_loaded"] == {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}


def test_metadata_has_required_fields(client):
    body = client.get("/v1/metadata").json()
    for key in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
        assert key in body


def test_push_counts_all_seed_contexts(loaded_client, dataset):
    counts = loaded_client.get("/v1/healthz").json()["contexts_loaded"]
    assert counts == {
        "category": len(dataset["categories"]),
        "merchant": len(dataset["merchants"]),
        "customer": len(dataset["customers"]),
        "trigger": len(dataset["triggers"]),
    }


def test_same_version_is_rejected_as_stale(client):
    push = {"scope": "merchant", "context_id": "m1", "version": 1, "payload": {"a": 1}}
    assert client.post("/v1/context", json=push).status_code == 200
    r = client.post("/v1/context", json=push)
    assert r.status_code == 409
    assert r.json() == {"accepted": False, "reason": "stale_version", "current_version": 1}


def test_higher_version_replaces(client):
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m1", "version": 1, "payload": {"v": 1}})
    r = client.post("/v1/context", json={"scope": "merchant", "context_id": "m1", "version": 2, "payload": {"v": 2}})
    assert r.status_code == 200 and r.json()["accepted"] is True
    assert client.app.state.bot.store.get("merchant", "m1") == {"v": 2}


def test_lower_version_reports_current(client):
    client.post("/v1/context", json={"scope": "merchant", "context_id": "m1", "version": 5, "payload": {}})
    r = client.post("/v1/context", json={"scope": "merchant", "context_id": "m1", "version": 3, "payload": {}})
    assert r.status_code == 409 and r.json()["current_version"] == 5


def test_invalid_scope_is_400(client):
    r = client.post("/v1/context", json={"scope": "planet", "context_id": "x", "version": 1, "payload": {}})
    assert r.status_code == 400
    assert r.json()["reason"] == "invalid_scope"


def test_malformed_body_is_400(client):
    r = client.post("/v1/context", json={"scope": "merchant", "version": "one"})
    assert r.status_code == 400
    assert r.json()["accepted"] is False


def test_teardown_wipes_state(loaded_client):
    assert loaded_client.post("/v1/teardown").status_code == 200
    counts = loaded_client.get("/v1/healthz").json()["contexts_loaded"]
    assert sum(counts.values()) == 0


def test_root_lists_endpoints(client):
    r = client.get("/")
    assert r.status_code == 200 and "/v1/tick" in r.json()["endpoints"]["POST"]


def test_healthz_answers_head_for_uptime_monitors(client):
    assert client.head("/v1/healthz").status_code == 200
    assert client.head("/").status_code == 200
