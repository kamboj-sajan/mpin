#!/usr/bin/env python3
"""Smoke-test a running bot end to end: python scripts/smoke.py [base_url]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

DS = Path(__file__).resolve().parent.parent / "dataset"
MERCHANT = "m_001_drmeera_dentist_delhi"


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
    with httpx.Client(base_url=base, timeout=30) as c:
        print("healthz ", c.get("/v1/healthz").json())
        print("metadata", c.get("/v1/metadata").json()["model"])

        merchant = next(m for m in json.loads((DS / "merchants_seed.json").read_text())["merchants"] if m["merchant_id"] == MERCHANT)
        trigger = next(t for t in json.loads((DS / "triggers_seed.json").read_text())["triggers"] if t["merchant_id"] == MERCHANT)
        category = json.loads((DS / "categories" / f"{merchant['category_slug']}.json").read_text())
        for scope, cid, payload in [
            ("category", category["slug"], category),
            ("merchant", MERCHANT, merchant),
            ("trigger", trigger["id"], trigger),
        ]:
            r = c.post("/v1/context", json={"scope": scope, "context_id": cid, "version": 1, "payload": payload})
            print("context ", scope, r.status_code, r.json())
        r = c.post("/v1/context", json={"scope": "merchant", "context_id": MERCHANT, "version": 1, "payload": merchant})
        print("stale   ", r.status_code, r.json())

        tick = c.post("/v1/tick", json={"now": "2026-04-26T10:30:00Z", "available_triggers": [trigger["id"]]}).json()
        print("tick    ", json.dumps(tick, ensure_ascii=False, indent=2))
        conv = tick["actions"][0]["conversation_id"]
        for msg in ["Yes, send it", "CONFIRM"]:
            r = c.post("/v1/reply", json={"conversation_id": conv, "merchant_id": MERCHANT, "from_role": "merchant", "message": msg})
            print("reply   ", msg, "->", json.dumps(r.json(), ensure_ascii=False))
        print("teardown", c.post("/v1/teardown").status_code)


if __name__ == "__main__":
    main()
