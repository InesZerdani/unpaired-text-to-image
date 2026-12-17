"""Load level against a LOCAL instance of the API: P50/P95 latency, throughput, error rate.

Sends `--requests` calls with `--concurrency` callers at once to /request (free text, n = 1) or
/generate (sheet, n = 1), then appends one summary line to ops/results/load.jsonl with the date,
the machine, the commit and the settings that /ready reports. Refuses any host but this machine.

Run: uv run python ops/load.py --url http://127.0.0.1:8765 --requests 20 --concurrency 1
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import numpy as np
from local import RESULTS, call, commit, machine, writer

TEXTS = [  # free requests in French: complete, incomplete, out of the catalogue
    "un petit cube rouge, caméra en haut, sur fond saumon",
    "une grande sphère bleue vue du bas sur un fond violet",
    "un petit cylindre blanc, caméra au milieu, fond turquoise",
    "un cône vert sur fond saumon",
    "une pyramide jaune",
]


def body(route: str, i: int) -> dict:
    if route == "request":
        return {"text": TEXTS[i % len(TEXTS)], "n": 1}
    return {"config": [i % 6, (i // 6) % 6, i % 2, i % 3, i % 3], "n": 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--route", choices=["request", "generate"], default="request")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    if urlparse(args.url).hostname not in {"127.0.0.1", "localhost"}:
        raise SystemExit(f"--url {args.url}: load tests run against this machine only")

    settings = call("GET", f"{args.url}/ready")["answer"]
    start = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        calls = list(
            pool.map(
                lambda i: call("POST", f"{args.url}/{args.route}", body(args.route, i)),
                range(args.requests),
            )
        )
    seconds = time.perf_counter() - start
    latency = np.array([c["latency_ms"] for c in calls])  # ms
    errors = [c for c in calls if c["status"] is None or c["status"] >= 500 or c["status"] == 429]
    statuses = {}
    for c in calls:
        statuses[str(c["status"])] = statuses.get(str(c["status"]), 0) + 1
    writer(RESULTS / "load.jsonl")(
        "load",
        label=args.label,
        machine=machine(),
        commit=commit(),
        route=f"/{args.route}",
        requests=args.requests,
        concurrency=args.concurrency,
        settings=settings.get("diffusion") if isinstance(settings, dict) else settings,
        p50_ms=round(float(np.percentile(latency, 50)), 1),
        p95_ms=round(float(np.percentile(latency, 95)), 1),
        max_ms=round(float(latency.max()), 1),
        throughput_rps=round(args.requests / seconds, 3),
        error_rate=round(len(errors) / args.requests, 3),
        statuses=statuses,
        duration_s=round(seconds, 2),
    )
