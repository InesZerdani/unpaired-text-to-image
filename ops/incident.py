"""Controlled incident on a local instance: the large LLM hangs, then comes back.

Starts two fake LLM servers (ops/fake_llm.py, small and large), the API with the stand-in cascade
(ops/stand_in_cascade.py) and sends free requests before, during and after the failure. The
alert rules of ops/alert.py run after every request on the API log, with a short window. Every
event goes with its time to ops/results/incident.jsonl, the API log to incident-api.jsonl and the
alert changes to incident-alerts.jsonl. No shared server is called.

Run: uv run python ops/incident.py [--window 30]
"""

import argparse
import tempfile
import time
from pathlib import Path

import alert
from local import RESULTS, call, commit, machine, start, stop, wait, writer

PORTS = {"api": 8768, "small": 8031, "large": 8032}
TEXTS = [  # incomplete requests: the small model leaves a factor absent, so the large one reads
    "un cube rouge sur fond saumon",
    "une petite sphère bleue, caméra en haut",
    "un grand cylindre, fond violet",
    "un petit cône vert, caméra au milieu, fond turquoise",  # complete: generates one image
]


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
    write("start", machine=machine(), commit=commit(), window_s=args.window)

    def send(phase: str, count: int, pause: float = 0.5) -> None:
        for i in range(count):
            r = call("POST", f"{url}/request", {"text": TEXTS[i % len(TEXTS)], "n": 1})
            a = r["answer"] if isinstance(r["answer"], dict) else {}
            keys = ("decision", "route", "degraded")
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

    small = fake("small", 0.1, work)
    large = fake("large", 0.3, work)
    env = {
        "CASCADE": "ops.stand_in_cascade",
        "SMALL_URL": f"http://127.0.0.1:{PORTS['small']}",
        "LARGE_URL": f"http://127.0.0.1:{PORTS['large']}",
        "LARGE_TIMEOUT_S": "2",
        "LLM_COOLDOWN": "10",
        "DB": str(work / "storage.db"),
        "IMAGES": str(work / "images"),
        "LOG_FILE": str(api_log),
    }
    args_api = ["uv", "run", "uvicorn", "api:app", "--host", "127.0.0.1", "--port"]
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
        for process in (api, small, large):
            stop(process)
