#!/usr/bin/env python3
"""Expand the seed dataset and write submission.jsonl for the 30 canonical test pairs.

    python scripts/make_submission.py               # writes ./submission.jsonl
    GEMINI_API_KEY=... python scripts/make_submission.py

Without a key every line comes from the deterministic templates; with a key each draft
is rewritten by Gemini Flash-Lite and kept only if it passes validation.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import logging
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot import compose_async  # noqa: E402
from vera.composer import Composer  # noqa: E402
from vera import templates  # noqa: E402
from vera.config import settings  # noqa: E402
from vera.llm import GeminiClient  # noqa: E402
from vera.prompts import make_rewriter  # noqa: E402


def load_generator():
    spec = importlib.util.spec_from_file_location("generate_dataset", ROOT / "dataset" / "generate_dataset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expand(out_dir: Path) -> dict:
    """Run the official generator (fixed seed) and return the expanded data in memory."""
    gen = load_generator()
    rnd = random.Random(gen.SEED)
    categories, m_seeds, c_seeds, t_seeds = gen.load_seeds(ROOT / "dataset")
    merchants = gen.expand_merchants(m_seeds, rnd)
    customers = gen.expand_customers(c_seeds, merchants, rnd)
    triggers = gen.expand_triggers(t_seeds, merchants, customers, rnd)
    gen.write_outputs(out_dir, categories, merchants, customers, triggers)
    gen.write_test_pairs(out_dir, triggers, rnd)
    return {
        "categories": categories,
        "merchants": {m["merchant_id"]: m for m in merchants},
        "customers": {c["customer_id"]: c for c in customers},
        "triggers": {t["id"]: t for t in triggers},
        "pairs": json.loads((out_dir / "test_pairs.json").read_text())["pairs"],
    }


async def build_lines(data: dict) -> list[dict]:
    composer = Composer(timeout_s=settings.llm_timeout_s)
    client = None
    if settings.use_llm and settings.llm_api_key:
        client = GeminiClient(
            api_key=settings.llm_api_key, base_url=settings.llm_base_url, model=settings.llm_model,
            rpm=settings.llm_rpm, timeout_s=20, reasoning_effort=settings.llm_reasoning_effort, retries=4,
        )
        composer.rewriter = make_rewriter(client)
    lines, rewritten = [], 0
    try:
        for pair in data["pairs"]:
            trigger = data["triggers"][pair["trigger_id"]]
            merchant = data["merchants"][pair["merchant_id"]]
            category = data["categories"][merchant["category_slug"]]
            customer = data["customers"].get(pair.get("customer_id")) if pair.get("customer_id") else None
            out = await compose_async(category, merchant, trigger, customer, composer=composer)
            lines.append({"test_id": pair["test_id"], **out})
            if client is not None and out["body"] != templates.build(category, merchant, trigger, customer).body:
                rewritten += 1
    finally:
        if client is not None:
            await client.aclose()
    if client is not None:
        print(f"Gemini ({client.model}) rewrote {rewritten}/{len(lines)}; the rest kept the verified template")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "submission.jsonl"))
    parser.add_argument("--expanded-dir", default=str(ROOT / "dataset" / "expanded"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    data = expand(Path(args.expanded_dir))
    lines = asyncio.run(build_lines(data))
    with open(args.out, "w", encoding="utf-8") as fh:
        for line in lines:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"wrote {len(lines)} lines to {args.out}")


if __name__ == "__main__":
    main()
