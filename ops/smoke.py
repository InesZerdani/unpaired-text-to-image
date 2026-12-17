"""Smoke test of the main routes of a running API that has no weights (CI, fresh container).

Run: uv run python ops/smoke.py --url http://127.0.0.1:8000
"""

import argparse

import requests

CHECKS = [  # method, route, body, expected status without checkpoints
    ("GET", "/health", None, 200),
    ("GET", "/ready", None, 503),  # down: no checkpoint
    ("GET", "/metrics", None, 200),
    ("GET", "/review", None, 200),
    ("GET", "/generate", None, 200),
    ("POST", "/generate", {"config": [2, 0, 0, 0, 2], "n": 1}, 503),
    ("POST", "/generate", {"config": [9, 0, 0, 0, 2], "n": 1}, 422),
    ("POST", "/request", {"text": ""}, 422),
    ("POST", "/request", {"text": "un petit cube rouge"}, 200),  # cascade rules: asks, degraded
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    failed = []
    for method, route, body, expected in CHECKS:
        r = requests.request(method, args.url + route, json=body, timeout=10)
        ok = r.status_code == expected and "X-Request-ID" in r.headers
        mark = "ok  " if ok else "FAIL"
        print(f"{mark} {method} {route} -> {r.status_code} (expected {expected})")
        failed += [] if ok else [route]
    metrics = requests.get(args.url + "/metrics", timeout=10).text
    if 'tti_requests_total{route="/health",status="200"}' not in metrics:
        failed.append("/metrics has no count of /health")
    if failed:
        raise SystemExit(f"smoke test failed on {failed}")
