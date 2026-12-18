"""Fake OpenAI-compatible LLM server for incident and load tests on this machine.

It stands in for the large LLM of the cascade so that no test ever loads the real one, a shared
server on another machine (the Qwen server of the Spark): load tests and incidents use this one,
which can be frozen and restored. It answers GET /v1/models and POST /v1/chat/completions; the
reply is the JSON sheet that a keyword reading of the last user message gives, with token counts.

Run: uv run python ops/fake_llm.py --port 8031 [--delay 0.2], delay before every answer
"""

import argparse
import json
import re
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WORDS = {  # factor -> {French keyword: catalogue value}
    "object_color": {
        "blanc": "white",
        "vert": "green",
        "rouge": "red",
        "bleu": "blue",
        "marron": "brown",
        "olive": "olive",
        "kaki": "olive",
        "jaune": "out_of_catalogue",
        "rose": "out_of_catalogue",
    },
    "object_shape": {
        "cone": "cone",
        "cube": "cube",
        "cylindre": "cylinder",
        "prisme": "hexagonal prism",
        "pyramide": "pyramid",
        "sphere": "sphere",
        "boule": "sphere",
    },
    "object_size": {"petit": "small", "grand": "large", "gros": "large"},
    "camera_height": {"haut": "top", "milieu": "center", "centre": "center", "bas": "bottom"},
    "background_color": {"violet": "purple", "turquoise": "sea green", "saumon": "salmon"},
}


def sheet(text: str) -> dict[str, str]:
    """One label per factor: the first keyword found, else absent."""
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    background = plain.split("fond", 1)[1] if "fond" in plain else ""
    found = {}
    for factor, words in WORDS.items():
        where = background if factor == "background_color" else plain.split("fond", 1)[0]
        hits = [value for word, value in words.items() if re.search(rf"\b{word}", where)]
        found[factor] = hits[0] if hits else "absent"
    return found


def handler(delay: float) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            time.sleep(delay)
            self.reply({"object": "list", "data": [{"id": "fake", "object": "model"}]})

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(delay)
            prompt = request["messages"][-1]["content"]
            content = json.dumps(sheet(prompt), ensure_ascii=False)
            self.reply(
                {
                    "id": "fake",
                    "object": "chat.completion",
                    "model": request.get("model", "fake"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(json.dumps(request["messages"])) // 4,
                        "completion_tokens": len(content) // 4,
                    },
                }
            )

        def log_message(self, *args) -> None:  # requests carry user text: not printed
            pass

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8031)
    parser.add_argument("--delay", type=float, default=0.2, help="s per completion")
    args = parser.parse_args()
    ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.delay)).serve_forever()
