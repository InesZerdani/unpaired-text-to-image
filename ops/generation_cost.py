"""Latency and GPU energy of one generation request: n images sampled, then checked.

For each number of sampling steps, runs `--repeats` requests after two warm-up ones and appends
one line to ops/results/generation_cost.jsonl: P50 and P95 latency, mean GPU power, energy and
CO2e per request. The power comes from nvidia-smi every 200 ms; the idle power is measured first,
for 15 s. On a DGX Spark these counters under-report the energy drawn by the board
(arXiv:2612.26400), and other processes may share the GPU: the line lists them.

Run on a machine with an NVIDIA GPU:
    python ops/generation_cost.py --diffusion checkpoints/d64_b2a_mean.pt --steps 50 25
"""

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import classifier  # noqa: E402
import diffusion  # noqa: E402

GUIDANCE = 2.0
CO2 = 51.9  # gCO2e/kWh, ADEME Base Carbone V23.6, element 43642, electricity mix France 2024
QUERY = ["nvidia-smi", "--format=csv,noheader,nounits"]


def power(watts: list[float], stop: threading.Event) -> None:
    """Append the GPU power to `watts` every 200 ms until `stop` is set."""
    process = subprocess.Popen(
        [*QUERY, "--query-gpu=power.draw", "-lms", "200"], stdout=subprocess.PIPE, text=True
    )
    for line in process.stdout:
        watts.append(float(line))
        if stop.is_set():
            break
    process.terminate()


def measure(run, seconds: float = 0) -> tuple[list[float], float, float]:
    """Latencies of run() (s), mean power (W) and duration (s) of the block; idle if run is None."""
    watts, stop = [], threading.Event()
    thread = threading.Thread(target=power, args=(watts, stop))
    thread.start()
    while not watts:  # the block starts with the first sample
        time.sleep(0.05)
    del watts[:]
    start = time.perf_counter()
    latencies = run() if run else time.sleep(seconds) or []
    duration = time.perf_counter() - start
    stop.set()
    thread.join()
    return latencies, float(np.mean(watts)), duration


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diffusion", required=True)
    parser.add_argument("--classifier", default="checkpoints/classifier.pt")
    parser.add_argument("--steps", type=int, nargs="+", default=[50], help="0 = DDPM, 1000 steps")
    parser.add_argument("--n", type=int, default=16, help="images per request")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "ops/results/generation_cost.jsonl"))
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    unet = diffusion.load(args.diffusion).cuda()
    judge = classifier.Classifier()
    judge.load_state_dict(torch.load(args.classifier, map_location="cpu"))
    judge = judge.eval().cuda()
    condition = torch.randn(args.n, diffusion.DIM, device="cuda")  # the time does not depend on it
    config = torch.zeros(5, dtype=torch.long, device="cuda")

    def request(steps: int) -> None:
        images = diffusion.sample(unet, condition, GUIDANCE, steps or None)  # (n, 3, 64, 64)
        classifier.check(judge, images, config)
        torch.cuda.synchronize()

    def block(steps: int) -> list[float]:
        latencies = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            request(steps)
            latencies.append(time.perf_counter() - start)
        return latencies

    others = subprocess.run(
        [*QUERY, "--query-compute-apps=process_name,used_memory"], capture_output=True, text=True
    ).stdout.split("\n")
    _, idle, _ = measure(None, 15)
    for steps in args.steps:
        request(steps), request(steps)  # warm-up
        latencies, watts, duration = measure(lambda steps=steps: block(steps))
        wh = watts * duration / 3600 / args.repeats  # Wh per request, GPU counter
        line = {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "host": platform.node(),
            "gpu": torch.cuda.get_device_name(),
            "other_gpu_processes": [o for o in others if o and "python" not in o],
            "diffusion": Path(args.diffusion).name,
            "parameters_m": round(sum(p.numel() for p in unet.parameters()) / 1e6, 1),
            "sampler": f"DDIM {steps}" if steps else "DDPM 1000",
            "n": args.n,
            "repeats": args.repeats,
            "seed": args.seed,
            "p50_s": round(float(np.percentile(latencies, 50)), 3),
            "p95_s": round(float(np.percentile(latencies, 95)), 3),
            "idle_w": round(idle, 1),
            "load_w": round(watts, 1),
            "wh_per_request": round(wh, 4),
            "wh_per_request_above_idle": round((watts - idle) * duration / 3600 / args.repeats, 4),
            "gco2e_per_request": round(wh * CO2 / 1000, 5),
        }
        print(line, flush=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(line) + "\n")
