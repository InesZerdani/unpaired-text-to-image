"""Stand-in for multi_llm.cascade with the same contract, for the incident and load tests.

The real cascade escalates to the large model only after its fine-tuned small model, whose
weights did not exist when these tests ran. This stand-in puts a server in place of the small
model (ops/fake_llm.py in the tests) and calls the large one when the small sheet leaves a factor
absent. Each call is bounded by LARGE_TIMEOUT_S; a failed large call opens a circuit for
LLM_COOLDOWN seconds, during which requests go straight to the fallback: the small sheet, marked
degraded, so the request is still answered.

Use: CASCADE=ops.stand_in_cascade SMALL_URL=... LARGE_URL=... uvicorn api:app
"""

import json
import os
import time

import requests

from multi_llm import schema

SMALL_URL = os.environ.get("SMALL_URL", "http://127.0.0.1:8031")
LARGE_URL = os.environ.get("LARGE_URL", "http://127.0.0.1:8032")
TIMEOUT = float(os.environ.get("LARGE_TIMEOUT_S", 5))  # s per LLM call
COOLDOWN = float(os.environ.get("LLM_COOLDOWN", 15))  # s the circuit stays open after a failure
MESSAGES = {"ask": "Pouvez-vous préciser : {}.", "refuse": "Hors catalogue : {}.", "generate": ""}
circuit = {"open_until": 0.0}


def complete(url: str, text: str, request_id: str) -> tuple[dict, dict]:
    """Sheet and token usage of one chat completion."""
    r = requests.post(
        f"{url}/v1/chat/completions",
        json={"model": "default", "messages": [{"role": "user", "content": text}]},
        headers={"X-Request-ID": request_id},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    body = r.json()
    return json.loads(body["choices"][0]["message"]["content"]), body["usage"]


def read(text: str, request_id: str) -> dict:
    start = time.perf_counter()
    sheet, usage = complete(SMALL_URL, text, request_id)
    tokens_in, tokens_out = usage["prompt_tokens"], usage["completion_tokens"]
    route, degraded, models = "small", False, ["small"]
    if "absent" in sheet.values():
        if time.monotonic() < circuit["open_until"]:
            route, degraded = "fallback", True
        else:
            try:
                sheet, usage = complete(LARGE_URL, text, request_id)
                tokens_in += usage["prompt_tokens"]
                tokens_out += usage["completion_tokens"]
                route, models = "large", ["small", "large"]
            except (requests.RequestException, ValueError, KeyError):
                circuit["open_until"] = time.monotonic() + COOLDOWN
                route, degraded = "fallback", True
    schema.check(sheet)
    decision = schema.decide(sheet)
    unsure = [name for name, label in sheet.items() if label in schema.STATUSES]
    return {
        "sheet": sheet,
        "decision": decision,
        "message": MESSAGES[decision].format(", ".join(unsure)),
        "confidence": 1 - len(unsure) / len(sheet),
        "route": route,
        "degraded": degraded,
        "models": models,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }
