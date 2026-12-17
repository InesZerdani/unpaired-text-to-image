"""SLOs of the API and its alert rules, evaluated on the JSON log that api.py writes (LOG_FILE).

An SLI is the share of good events among the events of a window. An alert rule fires when the
SLI of its window falls under its threshold with enough events, and resolves when it is back.
Each change of state is appended to the alert file with its time; nothing else is called.

Run: uv run python ops/alert.py --log data/api.jsonl [--every 5] [--window 60]
"""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path


def no_server_error(line: dict) -> tuple[int, int]:
    return line["status"] < 500, 1


def fast(line: dict) -> tuple[int, int]:  # 10 s: n = 1 to 4 images and the LLMs, under 30 s
    return line["status"] < 500 and line["latency_ms"] <= 10_000, 1


def accepted_images(line: dict) -> tuple[int, int]:
    n = line.get("n", 0)
    return n - line.get("rejected", 0), n


def full_reading(line: dict) -> tuple[int, int]:
    return "degraded" in line and not line["degraded"], "degraded" in line


SERVED = {"/request", "/generate"}
SLOS = [  # name, objective in French for the dashboard, SLI, routes, target, window (s)
    ("disponibilité", "requêtes sans erreur 5xx", no_server_error, SERVED, 0.99, 3600),
    ("latence", "requêtes servies en 10 s ou moins", fast, SERVED, 0.95, 3600),
    ("qualité", "images conformes au classifieur", accepted_images, SERVED, 0.80, 86400),
    ("lecture complète", "demandes lues sans mode dégradé", full_reading, {"/request"}, 0.90, 900),
]
RULES = [  # alert rules: SLO name, minimum events in the window, action of the runbook
    ("lecture complète", 3, "grand LLM injoignable : vérifier LARGE_URL et /ready"),
    ("disponibilité", 3, "erreurs 5xx : lire les lignes level=error du log, puis /ready"),
]


def read(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def measure(lines: list[dict], routes: set, sli, window: float, now: datetime) -> tuple[int, int]:
    """Good and total events of the routes in the last `window` seconds before `now`."""
    good = total = 0
    for line in lines:
        age = (now - datetime.fromisoformat(line["ts"])).total_seconds()
        if line.get("route") in routes and 0 <= age <= window:  # warnings have no route
            g, t = sli(line)
            good, total = good + int(g), total + int(t)
    return good, total


def slos(lines: list[dict], now: datetime) -> list[dict]:
    """Every SLO over its window ending at `now`: good and total events, SLI, whether it is met."""
    table = []
    for name, objective, sli, routes, target, window in SLOS:
        good, total = measure(lines, routes, sli, window, now)
        value = round(good / total, 4) if total else None
        met = None if value is None else value >= target
        table.append(
            {
                "slo": name,
                "objective": objective,
                "target": target,
                "window_s": window,
                "good": good,
                "total": total,
                "sli": value,
                "met": met,
            }
        )
    return table


def evaluate(lines: list[dict], now: datetime, window: float | None = None) -> list[dict]:
    """State of each rule; `window` replaces the SLO windows, to test the rules in minutes."""
    slos = {name: (sli, routes, target, span) for name, _, sli, routes, target, span in SLOS}
    states = []
    for name, minimum, action in RULES:
        sli, routes, target, span = slos[name]
        span = window or span
        good, total = measure(lines, routes, sli, span, now)
        value = good / total if total else None
        firing = total >= minimum and value < target
        states.append(
            {
                "rule": name,
                "state": "firing" if firing else "ok",
                "sli": None if value is None else round(value, 3),
                "target": target,
                "events": total,
                "window_s": span,
                "action": action,
            }
        )
    return states


def last_states(alerts: Path) -> dict[str, str]:
    return {line["rule"]: line["state"] for line in read(alerts)}


def check(log: Path, alerts: Path, window: float | None) -> list[dict]:
    """Evaluate the rules once; append and return the states that changed."""
    now = datetime.now(UTC)
    before = last_states(alerts)
    changed = [
        s for s in evaluate(read(log), now, window) if s["state"] != before.get(s["rule"], "ok")
    ]
    alerts.parent.mkdir(parents=True, exist_ok=True)
    with open(alerts, "a") as f:
        for state in changed:
            state = {"ts": now.isoformat(timespec="milliseconds"), **state}
            f.write(json.dumps(state, ensure_ascii=False) + "\n")
            print(("ALERT " if state["state"] == "firing" else "RESOLVED ") + json.dumps(state))
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=Path("data/api.jsonl"))
    parser.add_argument("--alerts", type=Path, default=Path("data/alerts.jsonl"))
    parser.add_argument("--window", type=float, help="s, replaces the SLO windows")
    parser.add_argument("--every", type=float, help="s between evaluations; once if absent")
    parser.add_argument("--slo", action="store_true", help="print the SLOs at the last log line")
    args = parser.parse_args()
    if args.slo:
        lines = read(args.log)
        end = datetime.fromisoformat(lines[-1]["ts"])
        table = slos(lines, end)
        print(
            json.dumps(
                {"ts": end.isoformat(), "log": str(args.log), "slos": table}, ensure_ascii=False
            )
        )
        raise SystemExit
    while True:
        check(args.log, args.alerts, args.window)
        if not args.every:
            break
        time.sleep(args.every)
