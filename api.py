"""HTTP API between the interface and the models (blocks 2 and 9).

Business routes: /request (free text), /generate (sheet), /review, /align, /audit.
Operations routes: /health (the process answers), /ready (it can serve), /metrics (Prometheus).
Each request writes one JSON line on stdout, and in LOG_FILE when set, under its X-Request-ID.
Every setting is an environment variable; .env.example lists them with their defaults.

Run: uv run uvicorn api:app --port 8000 --no-access-log
"""

import asyncio
import functools
import hashlib
import importlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections import defaultdict
from contextlib import closing
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import requests
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

import configurations
import storage

DB = Path(os.environ.get("DB", "data/storage.db"))
IMAGES = Path(os.environ.get("IMAGES", "data/generated"))
CHECKPOINTS = Path(os.environ.get("CHECKPOINTS", "checkpoints"))
# on a Spark, see data/MANIFEST.md
DATA = Path(os.environ.get("DATA", "/data/personal/datasets/mpi3d/mpi3d_real.npz"))
LOG_FILE = os.environ.get("LOG_FILE", "")  # JSON lines read by ops/alert.py and ops/dashboard.py
TIMEOUT = float(os.environ.get("TIMEOUT", 30))  # s
ALIGN_TIMEOUT = 300  # s, /align takes 45 s on a DGX Spark that is also training
GPU_WAIT = float(os.environ.get("GPU_WAIT", 20))  # s a generation waits for the GPU, then 429
# the cascade reads these two at each call; /ready probes them
LARGE_URL = os.environ.get("LARGE_URL", "http://127.0.0.1:8030")  # OpenAI-compatible server
SMALL_MODEL_DIR = os.environ.get("SMALL_MODEL_DIR", "")  # fine-tuned small model, model.pt
# module whose read(text, request_id) turns a free request into a sheet; ops/ has a stand-in
CASCADE = os.environ.get("CASCADE", "multi_llm.cascade")
READY_TIMEOUT = 2  # s, bound of the probe of the large LLM
DEVICE = os.environ.get("DEVICE") or (
    "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"
)
GUIDANCE = 2.0
# DDIM steps of diffusion.sample: 50 give the quality of the 1000 DDPM steps (0.935 vs 0.940)
SAMPLING_STEPS = int(os.environ.get("SAMPLING_STEPS", 50))
TEXT = "text_jepa_1.pt"  # seed 1, the text encoder of the results
TEXT_CHECK = "text_jepa_0.pt"  # seed 0, only used by /align to drop doubtful pairs
DIFFUSION_VERSION = os.environ.get("DIFFUSION_VERSION", "stable")  # the rollback switch
DIFFUSION_FILES = {
    # 64 channels, two blocks and attention; cosine schedule and bf16 for the candidate
    "stable": os.environ.get("DIFFUSION_STABLE", "d64_b2a_mean.pt"),
    "candidate": os.environ.get("DIFFUSION_CANDIDATE", "d64_b2a_cos.pt"),
}
if DIFFUSION_VERSION not in DIFFUSION_FILES:
    raise ValueError(f"DIFFUSION_VERSION = {DIFFUSION_VERSION!r}: expected stable or candidate")
DIFFUSION = DIFFUSION_FILES[DIFFUSION_VERSION]
MAX_IMAGES = 16  # 64-channel U-Net, 50 DDIM steps, Apple M5 GPU: 4 images in 1.3 s, 16 in 4.7 s
MAX_TEXT = 1000  # characters of a free request
ID = re.compile(r"[A-Za-z0-9._-]{1,64}")  # an X-Request-ID we accept from the caller

app = FastAPI()
REQUEST_ID: ContextVar[str] = ContextVar("REQUEST_ID", default="-")
FIELDS: ContextVar[dict] = ContextVar("FIELDS")  # extra fields of the request's log line
DEADLINE: ContextVar[float] = ContextVar("DEADLINE", default=float("inf"))  # time.monotonic()
gpu = threading.Lock()  # one generation at a time on the GPU


class Alignment(BaseModel):
    anchors: int = Field(18, ge=1, le=64)  # images Léa labels by hand, three bases
    seed: int = 0


class Sheet(BaseModel):
    config: tuple[int, ...]  # one value index per factor, in the order of FACTORS
    n: int = Field(MAX_IMAGES, ge=1, le=MAX_IMAGES)


class Free(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    n: int = Field(1, ge=1, le=MAX_IMAGES)


class Decision(BaseModel):
    id: int
    accepted: bool
    reviewer: str


# Metrics in the Prometheus text format, kept in memory by plain counters.

METRICS = {  # name -> (type, help), in the order of /metrics
    "tti_requests_total": ("counter", "HTTP requests by route and status"),
    "tti_request_seconds": ("histogram", "HTTP request latency by route"),
    "tti_images_generated_total": ("counter", "Images generated"),
    "tti_images_rejected_total": ("counter", "Generated images the attribute classifier rejects"),
    "tti_cascade_total": ("counter", "Free requests read by the cascade, by route and decision"),
    "tti_escalations_total": ("counter", "Free requests escalated to the large LLM"),
    "tti_fallbacks_total": ("counter", "Free requests answered by the fallback"),
    "tti_degraded_total": ("counter", "Free requests answered in degraded mode"),
    "tti_llm_tokens_total": ("counter", "LLM tokens by direction"),
}
BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30)  # s
lock = threading.Lock()
counters: dict[str, dict[tuple, float]] = defaultdict(lambda: defaultdict(float))
histograms: dict[str, list[float]] = {}  # route -> counts per bucket, +Inf, sum


def count(name: str, value: float = 1, **labels: str) -> None:
    assert name in METRICS, name
    with lock:
        counters[name][tuple(sorted(labels.items()))] += value


def observe(route: str, seconds: float) -> None:
    with lock:
        row = histograms.setdefault(route, [0.0] * (len(BUCKETS) + 2))
        for i, bound in enumerate(BUCKETS):
            row[i] += seconds <= bound  # cumulative, as Prometheus wants
        row[-2] += 1
        row[-1] += seconds


def labels(pairs) -> str:
    return "{" + ",".join(f'{k}="{v}"' for k, v in pairs) + "}" if pairs else ""


def exposition() -> str:
    lines = []
    with lock:
        for name, (kind, text) in METRICS.items():
            lines += [f"# HELP {name} {text}", f"# TYPE {name} {kind}"]
            if kind == "histogram":
                for route, row in sorted(histograms.items()):
                    for bound, n in zip([*BUCKETS, "+Inf"], row[:-1], strict=True):
                        pairs = [("route", route), ("le", bound)]
                        lines.append(f"{name}_bucket{labels(pairs)} {n:g}")
                    lines.append(f"{name}_count{labels([('route', route)])} {row[-2]:g}")
                    lines.append(f"{name}_sum{labels([('route', route)])} {row[-1]:.6f}")
            for key, value in sorted(counters[name].items()):
                lines.append(f"{name}{labels(key)} {value:g}")
    lines.append(f'tti_diffusion_info{{version="{DIFFUSION_VERSION}",file="{DIFFUSION}"}} 1')
    return "\n".join(lines) + "\n"


# One JSON log line per request; the user's text is never logged, only its length.


def note(**fields) -> None:
    """Add fields to the log line of the current request."""
    FIELDS.get({}).update(fields)


def log(line: dict) -> None:
    text = json.dumps(line, ensure_ascii=False, default=str)
    print(text, file=sys.stdout, flush=True)
    if LOG_FILE:
        with lock, open(LOG_FILE, "a") as f:
            f.write(text + "\n")


@app.middleware("http")
async def operate(request: Request, call_next):
    """Request id, bounded time, metrics and log line of every request."""
    given = request.headers.get("x-request-id", "")
    request_id = given if ID.fullmatch(given) else uuid.uuid4().hex
    REQUEST_ID.set(request_id)
    fields: dict = {}
    FIELDS.set(fields)
    limit = ALIGN_TIMEOUT if request.url.path == "/align" else TIMEOUT
    DEADLINE.set(time.monotonic() + limit)
    start = time.perf_counter()
    try:
        response = await asyncio.wait_for(call_next(request), limit)
    except TimeoutError:
        response = JSONResponse({"detail": f"{request.url.path} took more than {limit} s"}, 504)
    except Exception as e:  # an unexpected failure still gets its log line and its id
        fields["error"] = f"{type(e).__name__}: {e}"
        response = JSONResponse({"detail": f"{request.url.path} failed: {fields['error']}"}, 500)
    seconds = time.perf_counter() - start
    route = request.scope.get("route")
    route = route.path if route else "unmatched"  # the template, so /generate/{id} is one route
    count("tti_requests_total", route=route, status=str(response.status_code))
    observe(route, seconds)
    response.headers["X-Request-ID"] = request_id
    log(
        {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": "error" if response.status_code >= 500 else "info",
            "request_id": request_id,
            "method": request.method,
            "route": route,
            "status": response.status_code,
            "latency_ms": round(seconds * 1000, 1),
            **fields,
        }
    )
    return response


def need(path: Path) -> Path:
    if not path.exists():
        raise HTTPException(503, f"{path} is missing")
    return path


@functools.cache
def load(file: str, module: str, cls: str) -> torch.nn.Module:
    """Model module.cls with the weights of checkpoints/<file>, loaded once."""
    state = torch.load(need(CHECKPOINTS / file), map_location="cpu")
    model = getattr(importlib.import_module(module), cls)()
    model.load_state_dict(state)
    return model.eval().to(DEVICE)


@functools.cache
def load_unet(file: str) -> torch.nn.Module:
    """Diffusion model of checkpoints/<file>, loaded once."""
    import diffusion

    return diffusion.load(need(CHECKPOINTS / file)).to(DEVICE)


@functools.cache
def text_embeddings() -> np.ndarray:
    """(N_CONFIGS, DIM) embeddings of every description, computed once per process."""
    import text_jepa

    return text_jepa.embed_all(load(TEXT, "text_jepa", "Encoder"))


@functools.cache
def digest(path: Path, mtime_ns: int) -> str:
    """First 12 hex digits of the SHA-256 of a file, hashed once per version of the file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> JSONResponse:
    """down (503) without checkpoints or a writable database; degraded without an LLM."""
    files = (TEXT, DIFFUSION, "classifier.pt", "mapping.pt")
    missing = [f for f in files if not (CHECKPOINTS / f).exists()]
    checks = {"checkpoints": f"missing {', '.join(missing)}" if missing else "ok"}
    try:
        with closing(storage.connect(DB)) as con:  # a real write, rolled back
            con.execute(
                "INSERT INTO generations (config, versions, checked, created) VALUES (0, '', 0, '')"
            )
            con.rollback()
        IMAGES.mkdir(parents=True, exist_ok=True)
        if not os.access(IMAGES, os.W_OK):
            raise OSError(f"{IMAGES} is not writable")
        checks["storage"] = "ok"
    except (sqlite3.Error, OSError) as e:
        checks["storage"] = f"{DB}: {type(e).__name__}: {e}"
    small = Path(SMALL_MODEL_DIR) / "model.pt"
    checks["small_llm"] = "ok" if SMALL_MODEL_DIR and small.exists() else "no weights: rules only"
    try:
        answer = requests.get(f"{LARGE_URL}/v1/models", timeout=READY_TIMEOUT)
        checks["large_llm"] = "ok" if answer.ok else f"/v1/models answered {answer.status_code}"
    except requests.RequestException as e:
        checks["large_llm"] = f"{LARGE_URL} unreachable: {type(e).__name__}"
    if checks["checkpoints"] != "ok" or checks["storage"] != "ok":
        status = "down"
    else:
        llms = checks["small_llm"] == checks["large_llm"] == "ok"
        status = "ready" if llms else "degraded"
    note(ready=status)
    body = {
        "status": status,
        "checks": checks,
        "diffusion": {"version": DIFFUSION_VERSION, "file": DIFFUSION, "steps": SAMPLING_STEPS},
    }
    return JSONResponse(body, 503 if status == "down" else 200)


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(exposition(), media_type="text/plain; version=0.0.4")


@app.post("/align")
def align(body: Alignment) -> dict:
    """Match the image and text spaces, save the map that /generate uses.

    Only on the training configurations, as in generate.py: the held-out ones stay unseen.
    """
    text_model = load(TEXT, "text_jepa", "Encoder")
    image_model = load("image_jepa.pt", "image_jepa", "Encoder")
    need(DATA)
    import alignment
    import dataset
    import image_jepa
    import mapping
    import text_jepa

    rng = np.random.default_rng(body.seed)
    test_pool = dataset.held_out(dataset.HELD_OUT_SEED, dataset.N_HELD_OUT)
    train_pool = np.setdiff1d(np.arange(configurations.N_CONFIGS), test_pool)
    text = text_jepa.embed_all(text_model)[train_pool]  # (N, DIM)
    image = image_jepa.embed_all(image_model, dataset.load(str(DATA)))[train_pool]  # (N, DIM)
    row = {int(c): i for i, c in enumerate(train_pool)}  # configuration -> row
    labelled = []  # rows whose pair Léa gives
    while len(labelled) < body.anchors:
        group = [int(c) for c in alignment.base_anchors(6, rng)]
        if all(c in row for c in group):  # a whole group in the training pool
            labelled += [row[c] for c in group if row[c] not in labelled]
    labelled = np.array(labelled[: body.anchors])
    pairs = np.stack([labelled, labelled], axis=1)  # (m, 2), image row and text row
    # image i <-> text perm[i]; whitened because match assumes a pure rotation
    perm = alignment.match(alignment.whiten(image), alignment.whiten(text), pairs, rng)
    # a second text encoder is matched with the same anchors; a wrong pair rarely survives both
    other = text_jepa.embed_all(load(TEXT_CHECK, "text_jepa", "Encoder"))[train_pool]
    keep = perm == alignment.match(alignment.whiten(image), alignment.whiten(other), pairs, rng)
    to_image = mapping.fit(text[perm][keep], image[keep], body.seed)  # on the pairs both find
    torch.save(to_image.state_dict(), CHECKPOINTS / "mapping.pt")
    accuracy = float(np.mean(perm == np.arange(len(train_pool))))  # anchors included
    return {"anchors": train_pool[labelled].tolist(), "accuracy": accuracy, "kept": int(keep.sum())}


@app.get("/audit")
def audit() -> dict:
    """Factor values that an alignment without pairs can confuse."""
    text_model = load(TEXT, "text_jepa", "Encoder")
    import alignment
    import text_jepa

    return {"confusions": alignment.audit(text_jepa.embed_all(text_model))}


def run(config: tuple[int, ...], n: int) -> list[int]:
    """Generate n images of a configuration, check and store them; return their row ids."""
    try:
        index = configurations.encode(config)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    embeddings = text_embeddings()  # (N_CONFIGS, DIM)
    unet = load_unet(DIFFUSION)
    judge = load("classifier.pt", "classifier", "Classifier")
    need(CHECKPOINTS / "mapping.pt")  # written by /align
    import classifier
    import dataset
    import diffusion
    import mapping
    import text_jepa

    to_image = mapping.Map(text_jepa.DIM)
    to_image.load_state_dict(torch.load(CHECKPOINTS / "mapping.pt", map_location="cpu"))
    embedding = torch.tensor(embeddings[index], dtype=torch.float32)
    with torch.no_grad():
        condition = to_image(embedding[None]).to(DEVICE).repeat(n, 1)  # (n, DIM)
    wait = max(0.0, min(GPU_WAIT, DEADLINE.get() - time.monotonic()))
    if not gpu.acquire(timeout=wait):
        raise HTTPException(429, f"the GPU stayed busy for {wait:.0f} s, retry later")
    try:
        start = time.perf_counter()
        images = diffusion.sample(unet, condition, GUIDANCE, SAMPLING_STEPS)  # (n, 3, 64, 64)
        checked = classifier.check(judge, images, torch.tensor(config, device=DEVICE))  # (n,)
        sampling_ms = round((time.perf_counter() - start) * 1000, 1)
    finally:
        gpu.release()
    if time.monotonic() > DEADLINE.get():  # the caller already got a 504: store nothing
        log(
            {
                "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "level": "warning",
                "request_id": REQUEST_ID.get(),
                "event": "generation dropped after its timeout",
                "sampling_ms": sampling_ms,
            }
        )
        raise HTTPException(504, "the generation ended after the time limit")
    versions = {
        file: digest(CHECKPOINTS / file, (CHECKPOINTS / file).stat().st_mtime_ns)
        for file in (TEXT, "mapping.pt", DIFFUSION, "classifier.pt")
    }
    ids = []
    pixels = dataset.denormalize(images.cpu().numpy())  # (n, 64, 64, 3) uint8
    for image, ok in zip(pixels, checked, strict=True):
        ids.append(storage.record(DB, IMAGES, image, config, versions, bool(ok), REQUEST_ID.get()))
    rejected = int((~checked).sum())
    count("tti_images_generated_total", n)
    count("tti_images_rejected_total", rejected)
    note(n=n, rejected=rejected, ids=ids, diffusion=DIFFUSION_VERSION, sampling_ms=sampling_ms)
    return ids


@app.post("/generate")
def generate(sheet: Sheet) -> dict[str, list[int]]:
    return {"ids": run(sheet.config, sheet.n)}


@app.post("/request")
def free_request(body: Free) -> dict:
    """Read a free request with the multi-LLM cascade, then generate, ask or refuse."""
    from multi_llm import schema

    cascade = importlib.import_module(CASCADE)
    note(text_chars=len(body.text))
    try:
        reading = cascade.read(body.text, REQUEST_ID.get())
    except Exception as e:  # the cascade has its own fallback: reaching here is a bug in it
        raise HTTPException(502, f"{CASCADE}.read failed: {type(e).__name__}: {e}") from e
    count("tti_cascade_total", route=reading["route"], decision=reading["decision"])
    count("tti_escalations_total", reading["route"] == "large")
    count("tti_fallbacks_total", reading["route"] == "fallback")
    count("tti_degraded_total", bool(reading["degraded"]))
    count("tti_llm_tokens_total", reading["tokens_in"], direction="in")
    count("tti_llm_tokens_total", reading["tokens_out"], direction="out")
    note(
        decision=reading["decision"],
        cascade=reading["route"],
        degraded=bool(reading["degraded"]),
        confidence=reading["confidence"],
        models=reading["models"],
        tokens_in=reading["tokens_in"],
        tokens_out=reading["tokens_out"],
        llm_ms=reading["latency_ms"],
    )
    keys = ("sheet", "decision", "message", "confidence", "route", "degraded")
    answer = {key: reading[key] for key in keys}
    if reading["decision"] == "generate":
        answer["config"] = schema.to_config(reading["sheet"])
        answer["ids"] = run(answer["config"], body.n)
    return answer


@app.get("/generate")
def history() -> list[dict]:
    return storage.history(DB)


@app.get("/generate/{id}")
def image(id: int) -> FileResponse:
    paths = {row["id"]: row["path"] for row in storage.history(DB)}
    if id not in paths:
        raise HTTPException(404, f"generation {id} does not exist")
    return FileResponse(paths[id], media_type="image/png")


@app.get("/review")
def queue() -> list[dict]:
    return storage.pending(DB)


@app.post("/review")
def review(decision: Decision) -> dict[str, int]:
    try:
        storage.review(DB, decision.id, decision.accepted, decision.reviewer)
    except ValueError as e:
        raise HTTPException(404, str(e)) from e
    return {"id": decision.id}
