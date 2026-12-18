"""Cascade: a free French request -> a sheet, a decision (generate / ask / refuse), a message.

The fine-tuned small model answers first with constrained labels; its confidence is the minimum,
over the five fields, of the probability normalised over the allowed labels. Below the threshold
the large model is called with a JSON schema and a bounded timeout. If that call fails, the
small model's sheet is returned with degraded = true, and "ask" replaces "generate" because the
confidence was low. Without the small model's weights the lexical rules of rules.py answer, with
degraded = true. Importing this module needs neither transformers nor a GPU.

Settings, read from the environment at each call:
    LARGE_URL            large model server, OpenAI-compatible (default http://127.0.0.1:8030)
    LARGE_TIMEOUT_S      timeout of one large-model call in seconds (default 8)
    SMALL_MODEL_DIR      folder written by small_lm.py train (default: none, rules only)
    ESCALATION_THRESHOLD confidence below which the large model is called (default 0.727, from dev)
    LARGE_CACHE_PROMPT   "1" lets the server reuse the cached prompt prefix (default "0")

Use: from multi_llm.cascade import read; read("un cube rouge", "req-1")
"""

import functools
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from multi_llm import rules, schema  # noqa: E402

LARGE_MODEL = "qwen4-35b-a3b"
FIELD_FR = {
    "object_color": "la couleur de l'objet",
    "object_shape": "la forme de l'objet",
    "object_size": "la taille de l'objet",
    "camera_height": "la hauteur de la caméra",
    "background_color": "la couleur du fond",
}
VALUES_FR = {
    "white": "blanc", "green": "vert", "red": "rouge", "blue": "bleu", "brown": "marron",
    "olive": "olive", "cone": "cône", "cube": "cube", "cylinder": "cylindre",
    "hexagonal prism": "prisme hexagonal", "pyramid": "pyramide", "sphere": "sphère",
    "small": "petit", "large": "grand", "top": "en haut", "center": "au centre",
    "bottom": "en bas", "purple": "violet", "sea green": "vert d'eau", "salmon": "saumon",
}
LARGE_SYSTEM = (
    "Tu lis une requete d'utilisateur en francais et tu remplis une fiche de cinq etiquettes.\n"
    + (schema.__doc__ or "")
    + "\nChamps et valeurs du catalogue, dans l'ordre:\n"
    + "\n".join(f"- {n}: {', '.join(v)}" for n, v in schema.FACTORS.items())
    + f"\nStatuts possibles pour chaque champ: {', '.join(schema.STATUSES)}.\n"
    "Reponds uniquement par l'objet JSON de la fiche.")
SHEET_SCHEMA = {"type": "object", "additionalProperties": False,
                "required": list(schema.FACTORS),
                "properties": {n: {"type": "string", "enum": v} for n, v in schema.LABELS.items()}}


def settings() -> dict:
    env = os.environ
    return {"url": env.get("LARGE_URL", "http://127.0.0.1:8030"),
            "timeout": float(env.get("LARGE_TIMEOUT_S", "8")),
            "small_dir": env.get("SMALL_MODEL_DIR", ""),
            "threshold": float(env.get("ESCALATION_THRESHOLD", "0.727")),
            "cache_prompt": env.get("LARGE_CACHE_PROMPT", "0") == "1"}


@functools.cache
def load_small(model_dir: str):
    """The small model, or None when there are no weights to load."""
    if not model_dir or not (Path(model_dir) / "model.pt").exists():
        return None
    from multi_llm import small_lm  # imports torch and transformers, only here

    return small_lm.load(model_dir)


def ask_small(small, text: str) -> dict:
    """{"sheet", "confidence", "tokens_in"} of the small model for one request."""
    from multi_llm import small_lm

    lm, tok, gates, loops, allowed, _ = small
    return small_lm.predict(lm, tok, [text], loops, gates, allowed)[0]


def ask_large(text: str, url: str, timeout: float, cache_prompt: bool) -> dict:
    """The large model's sheet and usage; raises on any failure (network, timeout, bad JSON)."""
    body = {
        "model": LARGE_MODEL, "temperature": 0, "max_tokens": 200, "cache_prompt": cache_prompt,
        "messages": [{"role": "system", "content": LARGE_SYSTEM},
                     {"role": "user", "content": text}],
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "sheet", "strict": True, "schema": SHEET_SCHEMA}},
    }
    request = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                     {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    sheet = json.loads(reply["choices"][0]["message"]["content"])
    schema.check(sheet)
    return {"sheet": sheet, "tokens_in": reply["usage"]["prompt_tokens"],
            "tokens_out": reply["usage"]["completion_tokens"],
            "version": reply.get("system_fingerprint", "")}


def message(sheet: dict[str, str], decision: str) -> str:
    """The French question (ask) or refusal (refuse); empty for generate."""
    if decision == "refuse":
        parts = [f"{FIELD_FR[n]} ({', '.join(VALUES_FR[v] for v in schema.FACTORS[n])})"
                 for n, label in sheet.items() if label == "out_of_catalogue"]
        return ("Je ne peux pas générer cette image : une de vos demandes n'existe pas dans le "
                "catalogue. Valeurs disponibles pour " + " ; pour ".join(parts) + ".")
    if decision == "ask":
        parts = [f"{FIELD_FR[n]} ({', '.join(VALUES_FR[v] for v in schema.FACTORS[n])})"
                 for n, label in sheet.items() if label in schema.STATUSES]
        if not parts:  # a complete sheet held back because the confidence was low
            return "Je ne suis pas sûr d'avoir bien compris : pouvez-vous reformuler la demande ?"
        return "Pour générer l'image, pouvez-vous préciser " + " ; ".join(parts) + " ?"
    return ""


def read(text: str, request_id: str) -> dict:
    cfg = settings()
    t0 = time.perf_counter()
    small = load_small(cfg["small_dir"])
    tokens_in = tokens_out = 0
    if small is None:  # no weights: lexical rules, degraded
        sheet, confidence, route, degraded = rules.predict(text), 0.0, "fallback", True
        models = [{"name": "rules", "version": "1"}]
    else:
        answer = ask_small(small, text)
        sheet, confidence, route, degraded = answer["sheet"], answer["confidence"], "small", False
        tokens_in, tokens_out = answer["tokens_in"], len(schema.FACTORS)
        meta = small[5]
        models = [{"name": "Qwen/Qwen3.5-0.8B+finetune",
                   "version": f"base {meta['base_sha256'][:12]} "
                              f"train {meta['train_sha256'][:12]}"}]
        if confidence < cfg["threshold"]:
            try:
                large = ask_large(text, cfg["url"], cfg["timeout"], cfg["cache_prompt"])
                sheet, route = large["sheet"], "large"
                tokens_in += large["tokens_in"]
                tokens_out += large["tokens_out"]
                models.append({"name": LARGE_MODEL, "version": large["version"]})
            except Exception as error:  # any failure falls back to the small sheet
                print(f"{request_id}: large model failed ({error!r}), degraded", file=sys.stderr)
                route, degraded = "fallback", True
    decision = schema.decide(sheet)
    if decision == "generate" and confidence < cfg["threshold"] and route != "large":
        decision = "ask"  # low confidence and nobody to confirm it: do not generate
    return {"request_id": request_id, "sheet": sheet, "decision": decision,
            "message": message(sheet, decision) if decision != "generate" else "",
            "confidence": confidence, "route": route, "degraded": degraded, "models": models,
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "latency_ms": (time.perf_counter() - t0) * 1000}


if __name__ == "__main__":
    print(json.dumps(read(" ".join(sys.argv[1:]), "cli"), ensure_ascii=False, indent=1))
