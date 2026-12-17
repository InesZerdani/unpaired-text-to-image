"""Rollback test of the diffusion checkpoint on a local instance, recorded with timestamps.

1. Deploy the candidate (DIFFUSION_VERSION=candidate), generate one image.
2. Roll back to the stable checkpoint, generate one image: the stored row must carry the hash of
   the stable file, the earlier one the hash of the candidate.
3. Deploy a broken candidate (its file is missing): /ready must say down (503) and /generate 503.
4. Roll back again: /ready and /generate recover.
Writes ops/results/rollback.jsonl. Uses n = 1 and DDIM sampling, a few seconds on a Mac GPU.

Run: uv run python ops/rollback.py [--port 8766]
"""

import argparse
import sqlite3
import tempfile
from pathlib import Path

from local import RESULTS, call, commit, machine, start, stop, wait, writer

SHEET = {"config": [2, 1, 0, 0, 2], "n": 1}  # a small red cube, camera at the top, salmon


def deploy(version: str, candidate: str, port: int, work: Path, write) -> object:
    env = {
        "DIFFUSION_VERSION": version,
        "DIFFUSION_CANDIDATE": candidate,
        "DB": str(work / "storage.db"),
        "IMAGES": str(work / "images"),
        "LOG_FILE": str(RESULTS / "rollback-api.jsonl"),
    }
    args = ["uv", "run", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", str(port)]
    process = start([*args, "--no-access-log"], env, work / "api.out")
    seconds = wait(f"http://127.0.0.1:{port}/health")
    write("deployed", version=version, candidate=candidate, start_s=round(seconds, 1))
    return process


def stored(work: Path, ids: list[int]) -> list[dict]:
    with sqlite3.connect(work / "storage.db") as con:
        marks = ",".join("?" * len(ids))
        query = f"SELECT id, versions, request_id FROM generations WHERE id IN ({marks})"
        rows = con.execute(query, ids).fetchall()
    return [{"id": i, "versions": v, "request_id": r} for i, v, r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--candidate", default="diffusion_64_ema.pt")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    write = writer(RESULTS / "rollback.jsonl")
    work = Path(tempfile.mkdtemp(prefix="rollback-"))
    write("start", machine=machine(), commit=commit())

    steps = [
        ("candidate", args.candidate, "candidate deployed"),
        ("stable", args.candidate, "rolled back to stable"),
        ("candidate", "missing_candidate.pt", "broken candidate deployed"),
        ("stable", args.candidate, "rolled back after the broken candidate"),
    ]
    for version, candidate, step in steps:
        process = deploy(version, candidate, args.port, work, write)
        try:
            ready = call("GET", f"{url}/ready")
            write("ready", step=step, status=ready["status"], answer=ready["answer"])
            done = call("POST", f"{url}/generate", SHEET, **{"X-Request-ID": f"rollback-{version}"})
            ids = done["answer"].get("ids", []) if isinstance(done["answer"], dict) else []
            write(
                "generate",
                step=step,
                status=done["status"],
                latency_ms=done["latency_ms"],
                answer=done["answer"],
                rows=stored(work, ids) if ids else [],
            )
        finally:
            stop(process)
    write("end")
