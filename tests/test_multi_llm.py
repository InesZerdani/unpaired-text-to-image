"""Tests of the multi-LLM module that need no model: rules, threshold, cascade and fallback."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from multi_llm import cascade, evaluate_cascade, rules, schema

SHEET = {"object_color": "red", "object_shape": "cube", "object_size": "small",
         "camera_height": "top", "background_color": "purple"}


class FakeLarge(BaseHTTPRequestHandler):
    """Answers every chat completion with SHEET."""

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        body = json.dumps({"choices": [{"message": {"content": json.dumps(SHEET)}}],
                           "usage": {"prompt_tokens": 300, "completion_tokens": 40},
                           "system_fingerprint": "fake-1"}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_large():
    server = HTTPServer(("127.0.0.1", 0), FakeLarge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def fake_small(monkeypatch, confidence: float, sheet: dict | None = None):
    meta = {"base_sha256": "a" * 64, "train_sha256": "b" * 64}
    monkeypatch.setattr(cascade, "load_small", lambda _: (None, None, None, 1, None, meta))
    monkeypatch.setattr(cascade, "ask_small", lambda _, text: {
        "sheet": sheet or SHEET, "confidence": confidence, "tokens_in": 50})
    monkeypatch.setenv("SMALL_MODEL_DIR", "fake")
    monkeypatch.setenv("ESCALATION_THRESHOLD", "0.9")


def test_rules_read_a_plain_request():
    sheet = rules.predict("Un cube rouge, petit, vu de dessus, sur un fond violet.")
    assert sheet == SHEET


def test_rules_statuses():
    assert rules.predict("Une sphère verte")["camera_height"] == "absent"
    assert rules.predict("Un cube rouge ou bleu")["object_color"] == "ambiguous"
    assert rules.predict("Un cube rouge, non bleu")["object_color"] == "blue"
    assert rules.predict("Un cube jaune")["object_color"] == "out_of_catalogue"
    assert rules.predict("Un cube pas petit")["object_size"] == "large"


def test_decide_and_message():
    sheet = SHEET | {"object_shape": "out_of_catalogue"}
    assert schema.decide(sheet) == "refuse"
    assert "cône" in cascade.message(sheet, "refuse")  # names the catalogue values
    asked = cascade.message(SHEET | {"camera_height": "absent"}, "ask")
    assert "hauteur de la caméra" in asked
    assert cascade.message(SHEET, "generate") == ""


def test_wilson_and_mcnemar():
    low, high = evaluate_cascade.wilson(50, 100)
    assert 0.40 < low < 0.41 and 0.59 < high < 0.60
    assert evaluate_cascade.mcnemar_p(5, 5) == 1.0
    assert evaluate_cascade.mcnemar_p(10, 0) == pytest.approx(2 / 1024)


def test_choose_threshold_prefers_fewest_escalations():
    conf = [0.2, 0.5, 0.95, 0.99]
    small_ok = [False, False, True, True]
    large_ok = [True, True, True, True]
    chosen = evaluate_cascade.choose_threshold(conf, small_ok, large_ok)
    assert chosen["dev_exact"] == 4 and chosen["dev_escalated"] == 2
    assert chosen["threshold"] == 0.95  # escalates conf < 0.95
    never = evaluate_cascade.choose_threshold(conf, [True] * 4, large_ok)
    assert never["dev_escalated"] == 0


def test_no_weights_uses_rules_and_is_degraded(monkeypatch):
    monkeypatch.delenv("SMALL_MODEL_DIR", raising=False)
    result = cascade.read("Un cube rouge, petit, vu de dessus, fond violet", "r1")
    assert result["degraded"] and result["route"] == "fallback"
    assert result["models"][0]["name"] == "rules"
    assert result["decision"] == "ask" and result["message"]  # no confidence: do not generate


def test_confident_small_does_not_call_large(monkeypatch):
    fake_small(monkeypatch, 0.99)
    monkeypatch.setenv("LARGE_URL", "http://127.0.0.1:9")  # would fail if called
    result = cascade.read("peu importe", "r2")
    assert (result["route"], result["degraded"], result["decision"]) == ("small", False, "generate")
    assert result["tokens_out"] == 5 and set(result) >= {
        "sheet", "decision", "message", "confidence", "route", "degraded", "models",
        "tokens_in", "tokens_out", "latency_ms"}


def test_low_confidence_escalates(monkeypatch, fake_large):
    fake_small(monkeypatch, 0.3, SHEET | {"object_color": "blue"})
    monkeypatch.setenv("LARGE_URL", fake_large)
    result = cascade.read("peu importe", "r3")
    assert result["route"] == "large" and result["sheet"] == SHEET
    assert [m["name"] for m in result["models"]][-1] == cascade.LARGE_MODEL
    assert result["tokens_in"] == 350 and result["tokens_out"] == 45


def test_large_failure_falls_back_to_small_and_asks(monkeypatch):
    fake_small(monkeypatch, 0.3)
    monkeypatch.setenv("LARGE_URL", "http://127.0.0.1:9")  # closed port
    result = cascade.read("peu importe", "r4")
    assert result["route"] == "fallback" and result["degraded"]
    assert result["sheet"] == SHEET and result["decision"] == "ask"
