"""Small model: Qwen3.5-0.8B fine-tuned to fill the five-label sheet, optionally with loops.

Source: base weights Qwen/Qwen3.5-0.8B (24 layers = 6 x (3 Gated DeltaNet + 1 full attention),
d = 1024). Constrained decoding in one pass: the prompt is the request followed by the five field
names, and the token after each name is read among the first tokens of its allowed labels, so the
softmax is normalised over these labels (this is also the confidence used by the cascade).
Training is a full fine-tuning (embeddings frozen) in float32 weights with bfloat16 autocast.

Loop ablation (R passes): after layer 15, passes r = 2..R run layers 12-15 again with
h <- h + g_r * (block(h) - h), g_r a vector of 1024 initialised at zero, so any R gives the same
logits at the start (asserted). No decoding cache is used: every pass of every layer starts a
fresh recurrent state.

Run on a GPU machine (transformers is in the dependency group "llm"):
    uv run --group llm python multi_llm/small_lm.py train out=runs/r2 loops=2 epochs=2
    uv run --group llm python multi_llm/small_lm.py score model=runs/r2 data=<file>.jsonl
    uv run --group llm python multi_llm/small_lm.py zeroshot data=<file>.jsonl
"""

import hashlib
import json
import math
import platform
import random
import sys
import time
from datetime import date
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from multi_llm import schema  # noqa: E402

S = {  # settings, overridable as key=value on the command line
    "base": "/data/personal/projects/tti-final-2026-12-17/llm/qwen3.5-0.8b",
    "train": "multi_llm/data/train.jsonl",
    "data": "multi_llm/data/dev.jsonl",
    "out": "runs/r1",
    "model": "runs/r1",
    "loops": 1,  # R
    "epochs": 3,
    "n_train": 0,  # 0 = all of the training file
    "batch": 16,  # examples per step
    "lr": 2e-5,
    "gate_lr": 1e-3,
    "seed": 0,
    "results": "multi_llm/results",
}
LOOP_LAYERS = [12, 13, 14, 15]
N_LABELS = 10  # largest label set: 6 values + 4 statuses
ZERO_SHOT = (  # chat prompt of the model that is not fine-tuned, one question per field
    "Un utilisateur demande une image d'un objet tenu par un bras robot. Donne {what} qu'il "
    "demande, avec une seule étiquette de cette liste : {labels}.\n"
    "absent : la demande n'en dit rien. ambiguous : elle laisse plusieurs valeurs possibles. "
    "contradictory : elle affirme deux valeurs incompatibles. out_of_catalogue : elle demande une "
    "valeur qui n'est pas dans la liste.\n\nDemande : {text}\n\nRéponds par l'étiquette seule.")
WHAT = ["la couleur de l'objet", "la forme de l'objet", "la taille de l'objet",
        "la hauteur de la caméra", "la couleur du fond"]
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_base(base: str, dtype: torch.dtype, revision: str | None = None):
    """(text model, tokenizer); the vision tower is dropped. base is a folder or a Hub name."""
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    full = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=dtype, attn_implementation="sdpa", revision=revision)
    lm = full.model.language_model.to(DEVICE)
    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    tok.padding_side = "right"  # causal layers: padding after the last real token changes nothing
    return lm, tok


def label_ids(tok, space: str = " ") -> torch.Tensor:
    """(5, N_LABELS) first token of each allowed label, -1 where the field has fewer labels."""
    ids = torch.full((len(schema.LABELS), N_LABELS), -1)
    for f, labels in enumerate(schema.LABELS.values()):
        first = [tok.encode(space + label, add_special_tokens=False)[0] for label in labels]
        assert len(set(first)) == len(first), f"first tokens of {labels} are not distinct: {first}"
        ids[f, : len(first)] = torch.tensor(first)
    return ids


def hidden(lm, ids, loops: int, gates: torch.Tensor) -> torch.Tensor:
    """Final-norm hidden states: (B, T, C)."""
    h = lm.embed_tokens(ids)  # (B, T, C)
    pos = torch.arange(ids.shape[1], device=ids.device).view(1, 1, -1).expand(3, ids.shape[0], -1)
    pe = lm.rotary_emb(h, pos)

    def block(j, h):
        return lm.layers[j](h, position_embeddings=pe, attention_mask=None,
                            position_ids=pos[0], cache=None)

    for i in range(len(lm.layers)):
        h = block(i, h)
        if i == LOOP_LAYERS[-1]:
            for r in range(1, loops):  # extra passes, each with its own gate vector
                for j in LOOP_LAYERS:
                    h = h + gates[r - 1].to(h.dtype) * (block(j, h) - h)
    return lm.norm(h)


def encode(tok, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids (B, T), padded on the right, and the positions (B, 5) where labels are read."""
    fields = [tok.encode(f"\n{name}:", add_special_tokens=False) for name in schema.FACTORS]
    rows, read = [], []
    for text in texts:
        row = tok.encode(f"Demande : {text}", add_special_tokens=False)
        ends = []
        for field in fields:
            row = row + field
            ends.append(len(row) - 1)
        rows.append(torch.tensor(row))
        read.append(ends)
    # causal layers: the padding after the last field changes nothing before it
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=tok.pad_token_id)
    return ids.to(DEVICE), torch.tensor(read, device=DEVICE)


def forward(lm, ids, read, allowed, loops, gates) -> torch.Tensor:
    """(B, 5, N_LABELS) logits of the allowed labels, -inf where a field has fewer labels."""
    h = hidden(lm, ids, loops, gates)  # (B, T, C)
    h = h[torch.arange(len(ids), device=ids.device)[:, None], read]  # (B, 5, C)
    weight = lm.embed_tokens.weight[allowed.clamp(min=0)]  # (5, N_LABELS, C), tied output matrix
    logits = torch.einsum("bfc,fnc->bfn", h.float(), weight.float())
    return logits.masked_fill(allowed < 0, float("-inf"))


def zero_shot(lm, tok, text: str, allowed, gates) -> tuple[torch.Tensor, int]:
    """(5, N_LABELS) logits and number of input tokens of the model that is not fine-tuned.

    It is asked one field at a time, in its chat format.
    """
    out, n_in = [], 0
    for f, labels in enumerate(schema.LABELS.values()):
        question = ZERO_SHOT.format(what=WHAT[f], labels=", ".join(labels), text=text)
        chat = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = torch.tensor([tok.encode(chat, add_special_tokens=False)], device=DEVICE)
        n_in += ids.shape[1]
        read = torch.full((1, 5), ids.shape[1] - 1, device=DEVICE)
        out.append(forward(lm, ids, read, allowed, 1, gates)[0, f])
    return torch.stack(out), n_in


@torch.no_grad()
def predict(lm, tok, texts, loops, gates, allowed, header=False, chunk=16) -> list[dict]:
    """For each text: sheet, per-field probabilities of the chosen label, confidence, tokens_in.

    header = True asks the model that is not fine-tuned, with the instructions in the prompt.
    """
    out = []
    for i in range(0, len(texts), 1 if header else chunk):
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            if header:
                logits, n = zero_shot(lm, tok, texts[i], allowed, gates)
                logits, n_in = logits[None], [n]
            else:
                ids, read = encode(tok, texts[i : i + chunk])
                logits = forward(lm, ids, read, allowed, loops, gates)  # (B, 5, N_LABELS)
                n_in = (read[:, -1] + 1).tolist()
        p, best = logits.float().softmax(-1).max(-1)  # (B, 5), over the allowed labels only
        for probs, labels, n in zip(p.tolist(), best.tolist(), n_in, strict=True):
            sheet = {name: values[j]
                     for (name, values), j in zip(schema.LABELS.items(), labels, strict=True)}
            out.append({"sheet": sheet, "field_probs": probs, "confidence": min(probs),
                        "tokens_in": n})
    return out


def load(model_dir: str):
    """A fine-tuned model saved by train(): (lm, tok, gates, loops, allowed)."""
    meta = json.loads((Path(model_dir) / "meta.json").read_text())
    lm, tok = load_base(meta["base"], torch.bfloat16, meta.get("base_revision"))
    state = torch.load(Path(model_dir) / "model.pt", map_location=DEVICE)
    gates = state.pop("gates")
    lm.load_state_dict(state)
    return lm.eval(), tok, gates, meta["loops"], label_ids(tok).to(DEVICE), meta


def score(rows: list[dict], preds: list[dict]) -> dict:
    exact = [p["sheet"] == r["sheet"] for r, p in zip(rows, preds, strict=True)]
    field = {n: sum(p["sheet"][n] == r["sheet"][n] for r, p in zip(rows, preds, strict=True))
             for n in schema.FACTORS}
    decision = sum(schema.decide(p["sheet"]) == schema.decide(r["sheet"])
                   for r, p in zip(rows, preds, strict=True))
    return {"n": len(rows), "exact": sum(exact), "decision": decision, "fields": field}


def check_loop_init(lm, tok, allowed) -> None:
    """With zero gates, any number of loops gives exactly the logits of one pass."""
    ids, read = encode(tok, ["Un cube rouge, petit, vu de dessus, fond violet."])
    zeros = torch.zeros(3, lm.config.hidden_size, device=DEVICE)
    with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        ref = forward(lm, ids, read, allowed, 1, zeros)
        for loops in (2, 3, 4):
            got = forward(lm, ids, read, allowed, loops, zeros)
            assert torch.equal(ref, got), f"loops={loops}: logits differ at zero gates"
    print("loop check: R = 2, 3, 4 give the logits of R = 1 at zero gates")


def train() -> None:
    random.seed(S["seed"])
    torch.manual_seed(S["seed"])
    rows = read_jsonl(S["train"])
    if S["n_train"]:
        rows = rows[: S["n_train"]]
    dev = read_jsonl(S["data"])
    lm, tok = load_base(S["base"], torch.float32)
    allowed = label_ids(tok).to(DEVICE)
    loops = S["loops"]
    gates = torch.nn.Parameter(torch.zeros(max(loops - 1, 1), lm.config.hidden_size,
                                           device=DEVICE))
    check_loop_init(lm, tok, allowed)
    lm.embed_tokens.weight.requires_grad_(False)  # tied output matrix stays as pretrained
    layer_params = [p for p in lm.parameters() if p.requires_grad]
    groups = [{"params": layer_params, "lr": S["lr"]}]
    if loops > 1:
        groups.append({"params": [gates], "lr": S["gate_lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    steps = S["epochs"] * math.ceil(len(rows) / S["batch"])
    base_lrs = [g["lr"] for g in opt.param_groups]
    print(f"train {len(rows)} examples, R = {loops}, {steps} steps, seed {S['seed']}", flush=True)
    t0, step = time.time(), 0
    for epoch in range(S["epochs"]):
        random.shuffle(rows)
        for i in range(0, len(rows), S["batch"]):
            chunk = rows[i: i + S["batch"]]
            scale = min(1.0, (step + 1) / (0.05 * steps)) * (1 - step / steps)  # warmup, linear
            for g, lr in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = lr * scale
            ids, read = encode(tok, [r["text"] for r in chunk])
            target = torch.tensor([[schema.LABELS[n].index(r["sheet"][n]) for n in schema.FACTORS]
                                   for r in chunk], device=DEVICE)  # (B, 5)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                logits = forward(lm, ids, read, allowed, loops, gates)  # (B, 5, N_LABELS)
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), target.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer_params + [gates], 1.0)
            opt.step()
            step += 1
            if step % 20 == 0 or step == steps:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s",
                      flush=True)
        lm.eval()
        s = score(dev, predict(lm, tok, [r["text"] for r in dev], loops, gates.data, allowed))
        lm.train()
        print(f"epoch {epoch + 1} dev exact {s['exact']}/{s['n']}", flush=True)
    out = Path(S["out"])
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.to(torch.bfloat16) for k, v in lm.state_dict().items()}
    state["gates"] = gates.data.cpu()
    torch.save(state, out / "model.pt")
    meta = {"base": S["base"], "loops": loops, "epochs": S["epochs"], "steps": steps,
            "n_train": len(rows), "seed": S["seed"], "train_sha256": sha256(S["train"]),
            "base_sha256": sha256(next(Path(S["base"]).glob("*.safetensors"))),
            "train_seconds": time.time() - t0}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def score_command(zero_shot: bool) -> None:
    rows = read_jsonl(S["data"])
    if zero_shot:
        lm, tok = load_base(S["base"], torch.bfloat16)
        gates, loops, meta = torch.zeros(1, lm.config.hidden_size, device=DEVICE), 1, {}
        allowed = label_ids(tok, space="").to(DEVICE)
    else:
        lm, tok, gates, loops, allowed, meta = load(S["model"])
    preds = predict(lm, tok, [r["text"] for r in rows], loops, gates, allowed, header=zero_shot)
    result = score(rows, preds) | {
        "date": date.today().isoformat(), "machine": platform.node(),
        "data": S["data"], "data_sha256": sha256(S["data"]),
        "model": "zeroshot" if zero_shot else S["model"], "meta": meta,
        "preds": [p["sheet"] for p in preds]}
    print({k: v for k, v in result.items() if k != "preds"})
    Path(S["results"]).mkdir(parents=True, exist_ok=True)
    name = f"{'zeroshot' if zero_shot else Path(S['model']).name}_{Path(S['data']).stem}.json"
    (Path(S["results"]) / name).write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    command = sys.argv[1]
    for arg in sys.argv[2:]:
        key, value = arg.split("=", 1)
        S[key] = type(S[key])(value)
    {"train": train, "score": lambda: score_command(False),
     "zeroshot": lambda: score_command(True)}[command]()
