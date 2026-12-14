import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vera.app import create_app

DATASET = Path(__file__).resolve().parent.parent / "dataset"


def _load(name: str, key: str) -> dict:
    data = json.loads((DATASET / name).read_text())
    return {item[key]: item for item in data[name.split("_")[0]]}


@pytest.fixture(scope="session")
def dataset():
    categories = {}
    for f in (DATASET / "categories").glob("*.json"):
        d = json.loads(f.read_text())
        categories[d["slug"]] = d
    return {
        "categories": categories,
        "merchants": _load("merchants_seed.json", "merchant_id"),
        "customers": _load("customers_seed.json", "customer_id"),
        "triggers": _load("triggers_seed.json", "id"),
    }


@pytest.fixture
def client():
    return TestClient(create_app(use_llm=False))


@pytest.fixture
def loaded_client(client, dataset):
    """A client with every seed context pushed at version 1."""
    for slug, cat in dataset["categories"].items():
        client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": cat})
    for scope, key in (("merchant", "merchants"), ("customer", "customers"), ("trigger", "triggers")):
        for cid, payload in dataset[key].items():
            client.post("/v1/context", json={"scope": scope, "context_id": cid, "version": 1, "payload": payload})
    return client
