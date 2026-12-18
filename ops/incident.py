"""Controlled incident on a local instance: the large LLM hangs, then comes back.

Starts the API with the real cascade (multi_llm.cascade) and the real small model, and a fake
large LLM (ops/fake_llm.py on 127.0.0.1). The real large model is a shared server: it never
receives an incident or a load test, the fake one stands in so that it can be frozen and restored.
Free requests are sent before, during and after the failure: half of them are dev requests whose
small-model confidence is under the escalation threshold (they call the large LLM), half are
ordinary ones (the small model answers alone). The cascade has no circuit breaker: during the
failure every escalating request waits LARGE_TIMEOUT_S, then returns degraded. The alert rules of
ops/alert.py run after every request on the API log, with a short window. Every event goes with
its time to ops/results/incident.jsonl, the API log to incident-api.jsonl and the alert changes
to incident-alerts.jsonl.

Run: uv run --group llm python ops/incident.py [--window 30]
"""

import argparse
import json
import tempfile
import time
from pathlib import Path

import alert
from local import RESULTS, ROOT, call, commit, machine, start, stop, wait, writer

PORTS = {"api": 8768, "large": 8032}
THRESHOLD = 0.727  # ESCALATION_THRESHOLD of the cascade


def traffic() -> tuple[list[str], list[bool]]:
    """Dev requests alternating escalating (confidence under the threshold) and ordinary ones."""
    dev = [json.loads(line)["text"] for line in open(ROOT / "multi_llm/data/dev.jsonl")]
    confidence = json.load(open(ROOT / "multi_llm/results/threshold.json"))["confidences"]
    assert len(dev) == len(confidence), "one confidence per dev line"
    # the confidence moves by a few thousandths between CUDA and MPS: stay away from the threshold
    low = [t for t, c in zip(dev, confidence, strict=True) if c < THRESHOLD - 0.1]
    high = [t for t, c in zip(dev, confidence, strict=True) if c > THRESHOLD + 0.1][: len(low)]
    return [t for pair in zip(low, high, strict=False) for t in pair], [True, False] * len(low)


def fake(name: str, delay: float, work: Path):
    args = ["uv", "run", "python", "ops/fake_llm.py", "--port", str(PORTS[name])]
    process = start([*args, "--delay", str(delay)], {}, work / f"{name}.out")
    wait(f"http://127.0.0.1:{PORTS[name]}/v1/models", limit=60 + delay)
    return process


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=float, default=30, help="s, window of the alert rules")
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="incident-"))
    api_log, alerts = RESULTS / "incident-api.jsonl", RESULTS / "incident-alerts.jsonl"
    write = writer(RESULTS / "incident.jsonl")
    url = f"http://127.0.0.1:{PORTS['api']}"
    texts, escalating = traffic()
    write(
        "start",
        machine=machine(),
        commit=commit(),
        window_s=args.window,
        threshold=THRESHOLD,
        escalating_share=sum(escalating) / len(escalating),
    )

    def send(phase: str, count: int, pause: float = 0.5) -> None:
        for i in range(count):
            r = call("POST", f"{url}/request", {"text": texts[i % len(texts)], "n": 1})
            a = r["answer"] if isinstance(r["answer"], dict) else {}
            keys = ("decision", "route", "degraded", "confidence")
            write(
                "request",
                phase=phase,
                status=r["status"],
                latency_ms=r["latency_ms"],
                request_id=r["request_id"],
                **{k: a.get(k) for k in keys},
            )
            for change in alert.check(api_log, alerts, args.window):
                write("alert", phase=phase, **change)
            time.sleep(pause)

    large = fake("large", 0.3, work)
    env = {
        "SMALL_MODEL_DIR": "checkpoints/small_lm",
        "LARGE_URL": f"http://127.0.0.1:{PORTS['large']}",
        "LARGE_TIMEOUT_S": "2",
        "DB": str(work / "storage.db"),
        "IMAGES": str(work / "images"),
        "LOG_FILE": str(api_log),
    }
    args_api = ["uv", "run", "--group", "llm", "uvicorn", "api:app", "--host", "127.0.0.1"]
    args_api += ["--port"]
    api = start([*args_api, str(PORTS["api"]), "--no-access-log"], env, work / "api.out")
    try:
        wait(f"{url}/health")
        write("ready", phase="baseline", **call("GET", f"{url}/ready"))
        send("baseline", 8)

        stop(large)  # the large LLM now hangs: it accepts connections, answers after 120 s
        hang = ["uv", "run", "python", "ops/fake_llm.py", "--port", str(PORTS["large"])]
        large = start([*hang, "--delay", "120"], {}, work / "large.out")
        time.sleep(2)
        write("failure", what="large LLM hangs (answers after 120 s)", llm_timeout_s=2)
        write("ready", phase="failure", **call("GET", f"{url}/ready"))
        send("failure", 8)

        stop(large)
        large = fake("large", 0.3, work)
        write("repair", what="large LLM answers again")
        write("ready", phase="recovery", **call("GET", f"{url}/ready"))
        end = time.monotonic() + args.window + 15  # until the failures leave the window
        while time.monotonic() < end:
            send("recovery", 1, pause=2)
        write("end")
    finally:
        for process in (api, large):
            stop(process)
