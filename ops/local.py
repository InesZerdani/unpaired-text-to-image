"""Helpers of the ops scripts: start a local API or fake LLM, call it, write evidence lines.

Everything binds to 127.0.0.1. Evidence lines carry the date, the machine and the commit.
"""

import json
import os
import platform
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "ops" / "results"


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def machine() -> dict:
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    return {"host": socket.gethostname(), "os": platform.platform(), "cpu": cpu}


def commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout

    return git("rev-parse", "--short", "HEAD").strip() + (
        "-dirty" if git("status", "--porcelain") else ""
    )


def start(args: list[str], env: dict[str, str], log: Path) -> subprocess.Popen:
    """A process of this repo with extra environment variables, its output in `log`."""
    out = open(log, "a")  # closed with the process
    return subprocess.Popen(
        args, cwd=ROOT, env={**os.environ, **env}, stdout=out, stderr=subprocess.STDOUT
    )


def stop(process: subprocess.Popen) -> None:
    process.terminate()
    process.wait(10)


def wait(url: str, limit: float = 60) -> float:
    """Seconds until `url` answers, or raise after `limit` seconds."""
    start = time.perf_counter()
    while time.perf_counter() - start < limit:
        try:
            requests.get(url, timeout=1)
            return time.perf_counter() - start
        except requests.ConnectionError:
            time.sleep(0.2)
    raise TimeoutError(f"{url} did not answer within {limit} s")


def call(method: str, url: str, body: dict | None = None, timeout: float = 40, **headers) -> dict:
    """One HTTP call summarised for the evidence: status, latency, request id, JSON answer."""
    start = time.perf_counter()
    try:
        r = requests.request(method, url, json=body, timeout=timeout, headers=headers)
        answer = r.json() if "json" in r.headers.get("content-type", "") else r.text[:200]
        status, request_id = r.status_code, r.headers.get("X-Request-ID")
    except requests.RequestException as e:
        answer, status, request_id = f"{type(e).__name__}: {e}", None, None
    ms = round((time.perf_counter() - start) * 1000, 1)
    return {"status": status, "latency_ms": ms, "request_id": request_id, "answer": answer}


def writer(path: Path):
    """Append JSON lines to `path`, each with its time; also print them."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(event: str, **fields) -> dict:
        line = {"ts": now(), "event": event, **fields}
        with open(path, "a") as f:
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        print(json.dumps(line, ensure_ascii=False, default=str)[:300], flush=True)
        return line

    return write
