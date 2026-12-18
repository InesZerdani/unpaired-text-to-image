import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
import storage

CONFIG = (2, 0, 0, 0, 2)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api, "DB", tmp_path / "storage.db")
    monkeypatch.setattr(api, "IMAGES", tmp_path / "images")
    monkeypatch.setattr(api, "CHECKPOINTS", tmp_path / "checkpoints")  # empty: no model
    return TestClient(api.app)


@pytest.mark.parametrize("config", [[0, 0, 0], [6, 0, 0, 0, 0], [0, 0, 0, 0, -1]])
def test_generate_rejects_bad_config(client: TestClient, config: list[int]) -> None:
    response = client.post("/generate", json={"config": config, "n": 1})
    assert response.status_code == 422
    assert str(tuple(config)) in response.json()["detail"]  # the message of configurations.check


@pytest.mark.parametrize("body", [{"config": CONFIG, "n": 0}, {"config": "red cone"}, {}])
def test_generate_rejects_bad_body(client: TestClient, body: dict) -> None:
    assert client.post("/generate", json=body).status_code == 422


@pytest.mark.parametrize(
    ("method", "route", "body"),
    [
        ("POST", "/generate", {"config": CONFIG}),
        ("POST", "/align", {"anchors": 5}),
        ("GET", "/audit", None),
    ],
)
def test_missing_checkpoint_gives_503(
    client: TestClient, method: str, route: str, body: dict | None
) -> None:
    response = client.request(method, route, json=body)
    assert response.status_code == 503
    assert f"{api.TEXT} is missing" in response.json()["detail"]


def test_review_end_to_end(client: TestClient) -> None:
    image = np.full((64, 64, 3), 200, dtype=np.uint8)
    row = storage.record(api.DB, api.IMAGES, image, CONFIG, {"diffusion.pt": "abc"}, True)
    assert [r["id"] for r in client.get("/review").json()] == [row]
    assert client.get(f"/generate/{row}").headers["content-type"] == "image/png"

    decision = {"id": row, "accepted": True, "reviewer": "Léa"}
    assert client.post("/review", json=decision).status_code == 200
    assert client.get("/review").json() == []
    (saved,) = client.get("/generate").json()
    assert saved["accepted"] is True and saved["reviewer"] == "Léa"

    again = client.post("/review", json=decision)  # one decision per image
    assert again.status_code == 404
    assert f"generation {row}" in again.json()["detail"]
    assert client.get("/generate/99").status_code == 404


def test_timeout_gives_504(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "TIMEOUT", 0)
    response = client.get("/review")
    assert response.status_code == 504
    assert "/review" in response.json()["detail"]


SHEET = {
    "object_color": "red",
    "object_shape": "cone",
    "object_size": "small",
    "camera_height": "top",
    "background_color": "salmon",
}


def fake_read(decision: str, route: str = "small", degraded: bool = False, calls: list = None):
    """Stand-in for multi_llm.cascade.read, with the contract of the real one."""

    def read(text: str, request_id: str) -> dict:
        if calls is not None:
            calls.append(request_id)
        sheet = dict(SHEET, object_size="ambiguous") if decision == "ask" else SHEET
        return {
            "sheet": sheet,
            "decision": decision,
            "message": "Quelle taille ?" if decision == "ask" else "",
            "confidence": 0.9,
            "route": route,
            "degraded": degraded,
            "models": ["fake-small"],
            "tokens_in": 120,
            "tokens_out": 30,
            "latency_ms": 5.0,
        }

    return read


@pytest.fixture
def cascade(monkeypatch: pytest.MonkeyPatch):
    """Install a fake multi_llm.cascade module; the test sets its read."""
    import multi_llm

    module = types.ModuleType("multi_llm.cascade")
    monkeypatch.setitem(sys.modules, "multi_llm.cascade", module)
    monkeypatch.setattr(multi_llm, "cascade", module, raising=False)
    return module


def test_request_generates_with_the_request_id(
    client: TestClient, cascade, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    calls, runs = [], []
    cascade.read = fake_read("generate", calls=calls)
    monkeypatch.setattr(api, "run", lambda config, n: runs.append((config, n)) or [7])
    text = "un petit cône rouge, caméra en haut, fond saumon"
    response = client.post("/request", json={"text": text, "n": 1}, headers={"X-Request-ID": "r-1"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "r-1" and calls == ["r-1"]
    body = response.json()
    assert body["decision"] == "generate" and body["ids"] == [7]
    assert runs == [((2, 0, 0, 0, 2), 1)]
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["request_id"] == "r-1" and line["text_chars"] == len(text)
    assert text not in json.dumps(line)  # the text itself is never logged


@pytest.mark.parametrize("decision", ["ask", "refuse"])
def test_request_asks_or_refuses_without_generating(
    client: TestClient, cascade, monkeypatch: pytest.MonkeyPatch, decision: str
) -> None:
    cascade.read = fake_read(decision)
    monkeypatch.setattr(api, "run", lambda config, n: pytest.fail("no generation expected"))
    body = client.post("/request", json={"text": "un objet"}).json()
    assert body["decision"] == decision and "ids" not in body


def test_degraded_request_is_answered_and_counted(client: TestClient, cascade) -> None:
    cascade.read = fake_read("ask", route="fallback", degraded=True)
    assert client.post("/request", json={"text": "un cube"}).status_code == 200
    metrics = client.get("/metrics").text
    assert 'tti_cascade_total{decision="ask",route="fallback"}' in metrics
    assert 'tti_requests_total{route="/request",status="200"}' in metrics
    assert 'tti_request_seconds_bucket{route="/request",le="+Inf"}' in metrics


def test_cascade_failure_gives_502(client: TestClient, cascade) -> None:
    cascade.read = lambda text, request_id: 1 / 0
    response = client.post("/request", json={"text": "un cube"})
    assert response.status_code == 502
    assert "multi_llm.cascade.read failed: ZeroDivisionError" in response.json()["detail"]


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "x" * 1001}, {"text": "cube", "n": 17}])
def test_request_rejects_bad_body(client: TestClient, body: dict) -> None:
    assert client.post("/request", json=body).status_code == 422


def test_bad_request_id_is_replaced(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "a b\nc"})
    assert response.status_code == 200 and response.json() == {"status": "ok"}
    assert api.ID.fullmatch(response.headers["X-Request-ID"])


def test_ready_is_down_without_checkpoints(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "down" and api.TEXT in body["checks"]["checkpoints"]
    assert body["checks"]["storage"] == "ok"


def test_ready_is_degraded_without_the_large_llm(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for file in (api.TEXT, api.DIFFUSION, "classifier.pt", "mapping.pt"):
        (tmp_path / "checkpoints").mkdir(exist_ok=True)
        (tmp_path / "checkpoints" / file).touch()
    monkeypatch.setattr(api, "LARGE_URL", "http://127.0.0.1:9")  # nothing listens there
    body = client.get("/ready").json()
    assert body["status"] == "degraded" and "unreachable" in body["checks"]["large_llm"]


def test_alert_fires_then_resolves(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    from ops import alert

    start = datetime(2026, 12, 17, 12, tzinfo=UTC)

    def line(seconds: float, degraded: bool) -> dict:
        ts = (start + timedelta(seconds=seconds)).isoformat()
        return {"ts": ts, "route": "/request", "status": 200, "latency_ms": 9, "degraded": degraded}

    healthy = [line(s, False) for s in range(5)]
    broken = healthy + [line(10 + s, True) for s in range(4)]
    state = {s["rule"]: s for s in alert.evaluate(healthy, start + timedelta(seconds=6), 60)}
    assert state["lecture complète"]["state"] == "ok"
    state = {s["rule"]: s for s in alert.evaluate(broken, start + timedelta(seconds=15), 60)}
    assert state["lecture complète"]["state"] == "firing"  # 5 of 9 full readings < 90 %
    assert state["disponibilité"]["state"] == "ok"
    recovered = broken + [line(80 + s, False) for s in range(5)]
    state = {s["rule"]: s for s in alert.evaluate(recovered, start + timedelta(seconds=86), 60)}
    assert state["lecture complète"]["state"] == "ok"  # the failures left the 60 s window


def test_request_with_the_real_cascade_without_weights(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the small model, multi_llm.cascade answers with its rules, degraded."""
    monkeypatch.delenv("SMALL_MODEL_DIR", raising=False)
    response = client.post("/request", json={"text": "un petit cube rouge, caméra en haut"})
    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "fallback" and body["degraded"] is True
    assert body["decision"] in {"ask", "refuse"} and body["message"]
