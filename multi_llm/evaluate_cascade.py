"""Evaluation of the cascade: threshold on dev, then one run on test, then real traces.

Systems: rules, small zero-shot, small alone (B0), large alone (B1), cascade (V2), cascade with
one optimisation (V2opt: the server may reuse the cached prompt prefix of the large model).
Metrics: exact sheets k/n with Wilson interval, decision accuracy, accuracy per slice, requests
wrongly sent to generation, McNemar V2 against B1, P50/P95 latency (sequential, warm-up
excluded), tokens, escalation rate, GPU energy (nvidia-smi power sampled over blocks of at
least 16 s, GPU only, so a lower bound), CO2e and electricity cost.

Run on the GPU machine that holds the small model; the large model server (LARGE_URL) is called
over HTTP. remote_gpu= (empty) says that it runs on this same GPU, which is then counted once:
    uv run --group llm python multi_llm/evaluate_cascade.py dev model=runs/r2
    uv run --group llm python multi_llm/evaluate_cascade.py test model=runs/r2
    uv run --group llm python multi_llm/evaluate_cascade.py traces model=runs/r2
"""

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from multi_llm import cascade, rules, schema  # noqa: E402

S = {  # settings, overridable as key=value on the command line
    "model": "runs/r1",
    "dev": "multi_llm/data/dev.jsonl",
    "test": "multi_llm/data/test.jsonl",
    "results": "multi_llm/results",
    "large_url": os.environ.get("LARGE_URL", "http://127.0.0.1:8030"),
    # ssh name of the machine that serves the large model; "" when it is this machine, and
    # then the one GPU is counted once
    "remote_gpu": "spark",
    "timeout": 60.0,
}
WARMUP = 3  # requests sent before timing starts, never counted
MIN_BLOCK_S = 16.0  # an energy measurement covers at least this many seconds
CO2_G_PER_KWH = 51.9  # ADEME Base Carbone V23.6, 2024 French mix, +/- 10 %
PRICE_EUR_PER_KWH = 0.25  # ASSUMED electricity price, not measured nor sourced
SYSTEM_GPUS = {"rules": [], "zeroshot": ["local"], "B0": ["local"], "B1": ["remote"],
               "V2": ["local", "remote"], "V2opt": ["local", "remote"]}


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval of a proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def choose_threshold(confidences: list[float], small_ok: list[bool], large_ok: list[bool]
                     ) -> dict:
    """Threshold on dev: most exact sheets, then fewest escalations (escalate when conf < t)."""
    candidates = [0.0] + sorted(set(confidences))
    best = None
    for t in candidates:
        escalated = [c < t for c in confidences]
        exact = sum(lo if e else so for e, so, lo in zip(escalated, small_ok, large_ok,
                                                         strict=True))
        key = (-exact, sum(escalated))
        if best is None or key < best[0]:
            best = (key, t, exact, sum(escalated))
    return {"threshold": best[1], "dev_exact": best[2], "dev_escalated": best[3],
            "dev_n": len(confidences)}


class PowerSampler:
    """GPU power in watts from nvidia-smi, every 200 ms, locally or through ssh."""

    def __init__(self, ssh: str | None = None):
        cmd = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
               "-lms", "200"]
        if ssh:  # -tt: closing the connection stops the remote nvidia-smi
            cmd = ["ssh", "-tt", ssh, "timeout", "3000"] + cmd
        self.samples: list[float] = []
        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                        text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        while not self.samples:  # the block starts once the first sample is in
            time.sleep(0.05)

    def _read(self) -> None:
        for line in self.process.stdout:
            try:
                self.samples.append(float(line.strip()))
            except ValueError:
                pass  # banner or blank line

    def stop(self) -> float:
        self.process.terminate()
        self.thread.join(timeout=5)
        return float(np.mean(self.samples))


def gpu_report() -> str:
    """nvidia-smi compute apps on both machines, to say which other processes use the GPU."""
    local = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                            "--format=csv"], capture_output=True, text=True).stdout
    if not S["remote_gpu"]:
        return f"local (also serves the large model):\n{local}"
    remote = subprocess.run(["ssh", "-n", S["remote_gpu"], "nvidia-smi",
                             "--query-compute-apps=pid,process_name,used_memory",
                             "--format=csv"], capture_output=True, text=True).stdout
    return f"local:\n{local}\nremote:\n{remote}"


def idle_power() -> dict[str, float]:
    """Mean power of each GPU for MIN_BLOCK_S seconds while this script sends nothing."""
    samplers = {"local": PowerSampler()}
    if S["remote_gpu"]:
        samplers["remote"] = PowerSampler(S["remote_gpu"])
    time.sleep(MIN_BLOCK_S)
    return {name: s.stop() for name, s in samplers.items()}


def run_pass(fn, rows: list[dict]) -> list[dict]:
    out = []
    for i, row in enumerate(rows):
        t0 = time.perf_counter()
        result = fn(row["text"], f"eval-{i}")
        result["latency_ms"] = (time.perf_counter() - t0) * 1000
        out.append(result)
    return out


def measure(name: str, fn, rows: list[dict], warmup_rows: list[dict], idle: dict) -> dict:
    """Run one system on rows; results and latencies come from the first pass, the energy from
    as many passes as it takes to cover MIN_BLOCK_S seconds."""
    run_pass(fn, warmup_rows[:WARMUP])
    gpus = SYSTEM_GPUS[name]
    if not S["remote_gpu"]:
        gpus = ["local"] if gpus else []
    samplers = {g: PowerSampler(S["remote_gpu"] if g == "remote" else None) for g in gpus}
    t0 = time.perf_counter()
    results = run_pass(fn, rows)
    passes = 1
    while time.perf_counter() - t0 < MIN_BLOCK_S:
        run_pass(fn, rows)
        passes += 1
    seconds = time.perf_counter() - t0
    power = {g: s.stop() for g, s in samplers.items()}
    n_requests = passes * len(rows)
    raw_wh = sum(power.values()) * seconds / 3600
    above_wh = sum(max(0.0, power[g] - idle[g]) for g in gpus) * seconds / 3600
    return {"results": results, "passes": passes, "block_seconds": seconds, "power_w": power,
            "idle_w": {g: idle[g] for g in gpus}, "raw_wh_per_request": raw_wh / n_requests,
            "above_idle_wh_per_request": above_wh / n_requests}


def summarise(name: str, run: dict, rows: list[dict]) -> dict:
    results = run["results"]
    exact = [r["sheet"] == row["sheet"] for r, row in zip(results, rows, strict=True)]
    truth = [schema.decide(row["sheet"]) for row in rows]
    decision = [r["decision"] == t for r, t in zip(results, truth, strict=True)]
    wrong_generate = sum(r["decision"] == "generate" and t != "generate"
                         for r, t in zip(results, truth, strict=True))
    lat = np.array([r["latency_ms"] for r in results])
    slices = {}
    for s in sorted({row.get("slice", "all") for row in rows}):
        idx = [i for i, row in enumerate(rows) if row.get("slice", "all") == s]
        slices[s] = [sum(exact[i] for i in idx), len(idx)]
    kwh = run["raw_wh_per_request"] / 1000
    above_kwh = run["above_idle_wh_per_request"] / 1000
    success = max(sum(exact), 1) / len(rows)
    n = len(rows)
    return {
        "exact": [sum(exact), n, *wilson(sum(exact), n)],
        "decision": [sum(decision), n, *wilson(sum(decision), n)],
        "wrong_generate": [wrong_generate, sum(t != "generate" for t in truth)],
        "slices": slices,
        "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
        "tokens_in_mean": float(np.mean([r.get("tokens_in", 0) for r in results])),
        "tokens_out_mean": float(np.mean([r.get("tokens_out", 0) for r in results])),
        "escalation_rate": float(np.mean([r.get("route") == "large" for r in results])),
        "raw_wh_per_request": run["raw_wh_per_request"],
        "above_idle_wh_per_request": run["above_idle_wh_per_request"],
        "raw_wh_per_success": run["raw_wh_per_request"] / success,
        "above_idle_wh_per_success": run["above_idle_wh_per_request"] / success,
        "co2e_g_per_request": kwh * CO2_G_PER_KWH,
        "cost_eur_per_1000_requests_raw": kwh * 1000 * PRICE_EUR_PER_KWH,
        "cost_eur_per_1000_requests_above_idle": above_kwh * 1000 * PRICE_EUR_PER_KWH,
        "energy_block": {k: run[k] for k in ("passes", "block_seconds", "power_w", "idle_w")},
        "exact_flags": exact,
    }


def systems(model_dir: str) -> dict:
    """name -> function (text, request_id) -> {"sheet", "decision", tokens, route}."""
    from multi_llm import small_lm

    os.environ["LARGE_URL"] = S["large_url"]
    os.environ["LARGE_TIMEOUT_S"] = str(S["timeout"])
    os.environ["SMALL_MODEL_DIR"] = model_dir
    small = cascade.load_small(model_dir)
    base_lm, base_tok = small_lm.load_base(small[5]["base"], small_lm.torch.bfloat16)
    base_gates = small_lm.torch.zeros(1, base_lm.config.hidden_size, device=small_lm.DEVICE)
    base_allowed = small_lm.label_ids(base_tok, space="").to(small_lm.DEVICE)

    def with_decision(sheet, **extra):
        return {"sheet": sheet, "decision": schema.decide(sheet), **extra}

    def rules_fn(text, _):
        return with_decision(rules.predict(text), route="rules")

    def zeroshot_fn(text, _):
        p = small_lm.predict(base_lm, base_tok, [text], 1, base_gates, base_allowed,
                             header=True)[0]
        return with_decision(p["sheet"], tokens_in=p["tokens_in"], tokens_out=5, route="small")

    def b0_fn(text, _):
        p = cascade.ask_small(small, text)
        return with_decision(p["sheet"], tokens_in=p["tokens_in"], tokens_out=5, route="small")

    def b1_fn(text, _):
        large = cascade.ask_large(text, S["large_url"], S["timeout"], False)
        return with_decision(large["sheet"], tokens_in=large["tokens_in"],
                             tokens_out=large["tokens_out"], route="large")

    def v2_fn(text, request_id):
        return cascade.read(text, request_id)

    def v2opt_fn(text, request_id):
        os.environ["LARGE_CACHE_PROMPT"] = "1"
        try:
            return cascade.read(text, request_id)
        finally:
            os.environ["LARGE_CACHE_PROMPT"] = "0"

    return {"rules": rules_fn, "zeroshot": zeroshot_fn, "B0": b0_fn, "B1": b1_fn, "V2": v2_fn,
            "V2opt": v2opt_fn}


def dev_stage() -> None:
    """Small and large sheets on dev, then the threshold that maximises dev exact sheets."""
    rows = read_jsonl(S["dev"])
    os.environ["SMALL_MODEL_DIR"] = S["model"]
    small = cascade.load_small(S["model"])
    answers = [cascade.ask_small(small, r["text"]) for r in rows]
    large = []
    for i, r in enumerate(rows):
        large.append(cascade.ask_large(r["text"], S["large_url"], S["timeout"], False))
        print(f"dev large {i + 1}/{len(rows)}", flush=True)
    small_ok = [a["sheet"] == r["sheet"] for a, r in zip(answers, rows, strict=True)]
    large_ok = [lg["sheet"] == r["sheet"] for lg, r in zip(large, rows, strict=True)]
    chosen = choose_threshold([a["confidence"] for a in answers], small_ok, large_ok)
    chosen |= {"dev_small_exact": sum(small_ok), "dev_large_exact": sum(large_ok),
               "dev_sha256": sha256(S["dev"]), "model": S["model"],
               "date": date.today().isoformat(),
               "confidences": [a["confidence"] for a in answers]}
    Path(S["results"]).mkdir(parents=True, exist_ok=True)
    Path(S["results"], "threshold.json").write_text(json.dumps(chosen, indent=1))
    print({k: v for k, v in chosen.items() if k != "confidences"})


def test_stage() -> None:
    threshold = json.loads(Path(S["results"], "threshold.json").read_text())["threshold"]
    os.environ["ESCALATION_THRESHOLD"] = str(threshold)
    rows = read_jsonl(S["test"])
    warmup = read_jsonl(S["dev"])
    fns = systems(S["model"])
    apps_start = gpu_report()
    idle = idle_power()
    runs, summary = {}, {}
    for name, fn in fns.items():
        runs[name] = measure(name, fn, rows, warmup, idle)
        summary[name] = summarise(name, runs[name], rows)
        print(name, {k: v for k, v in summary[name].items()
                     if k not in ("exact_flags", "energy_block", "slices")}, flush=True)
    idle_end = idle_power()
    b = [x and not y for x, y in zip(summary["V2"]["exact_flags"],
                                      summary["B1"]["exact_flags"], strict=True)]
    c = [y and not x for x, y in zip(summary["V2"]["exact_flags"],
                                      summary["B1"]["exact_flags"], strict=True)]
    out = {"date": date.today().isoformat(), "machine": platform.node(),
           "test": S["test"], "test_sha256": sha256(S["test"]), "model": S["model"],
           "model_meta": json.loads(Path(S["model"], "meta.json").read_text()),
           "threshold": threshold, "co2_g_per_kwh": CO2_G_PER_KWH,
           "price_eur_per_kwh_assumed": PRICE_EUR_PER_KWH,
           "mcnemar_V2_vs_B1": {"v2_only": sum(b), "b1_only": sum(c),
                                "p": mcnemar_p(sum(b), sum(c))},
           "idle_w_start": idle, "idle_w_end": idle_end,
           "gpu_apps_start": apps_start, "gpu_apps_end": gpu_report(),
           "summary": summary,
           "predictions": {n: [r["sheet"] for r in runs[n]["results"]] for n in runs}}
    Path(S["results"], "cascade_test.json").write_text(json.dumps(out, indent=1))


def traces_stage() -> None:
    """Real requests through cascade.read: escalation, refusal, question, failure, recovery."""
    threshold = json.loads(Path(S["results"], "threshold.json").read_text())["threshold"]
    os.environ.update({"ESCALATION_THRESHOLD": str(threshold), "SMALL_MODEL_DIR": S["model"],
                       "LARGE_URL": S["large_url"], "LARGE_TIMEOUT_S": "30"})
    wanted = {"escalation", "refusal", "question"}
    found, out = {}, []
    for i, row in enumerate(read_jsonl(S["dev"])):
        if wanted <= set(found):
            break
        result = cascade.read(row["text"], f"trace-{i}")
        kind = ("escalation" if result["route"] == "large" else
                "refusal" if result["decision"] == "refuse" else
                "question" if result["decision"] == "ask" else None)
        if kind in wanted and kind not in found:
            found[kind] = (row["text"], result)
            out.append({"case": kind, "text": row["text"], "result": result})
    if "escalation" in found:
        text = found["escalation"][0]
        os.environ["LARGE_URL"] = "http://127.0.0.1:9"  # closed local port
        out.append({"case": "large_model_failure", "text": text,
                    "result": cascade.read(text, "trace-failure")})
        os.environ["LARGE_URL"] = S["large_url"]
        out.append({"case": "recovery", "text": text,
                    "result": cascade.read(text, "trace-recovery")})
    path = Path(S["results"], "traces.jsonl")
    path.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
    print("cases:", [o["case"] for o in out])


if __name__ == "__main__":
    stage = sys.argv[1]
    for arg in sys.argv[2:]:
        key, value = arg.split("=", 1)
        S[key] = type(S[key])(value)
    {"dev": dev_stage, "test": test_stage, "traces": traces_stage}[stage]()
