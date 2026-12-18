# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic>=1", "numpy"]
# [tool.uv]
# exclude-newer = "2026-12-10T00:00:00Z"
# ///
"""Training data of the small model: the sheet first, then Claude Haiku writes the request.

A sheet and a phenomenon are drawn at random under the rules of schema.py, so the label is known
by construction. Haiku writes one French request per sheet, then reads every request again
without its sheet; build() keeps the requests whose two labels agree and drops the near
duplicates of the dev and test sets. The dev and test texts never enter a writing prompt.

Run, with a Claude API credential (ant auth login, or ANTHROPIC_API_KEY):
    uv run multi_llm/make_data.py write 20000   # appends to data/raw.jsonl
    uv run multi_llm/make_data.py build         # data/raw.jsonl -> data/train.jsonl
    uv run multi_llm/make_data.py dev           # accuracy of the reading prompt on dev.jsonl
"""

import json
import random
import re
import sys
import time
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).parent.parent))
import configurations
from multi_llm import schema

DATA = Path(__file__).parent / "data"
MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.05, 0.25  # $ per million tokens, batch price (half of $0.10 and $0.50)
GROUP = 10  # sheets per request
DUPLICATE = 0.6  # Jaccard index of the character 4-grams above which two texts are duplicates

FRENCH = {
    "object_color": ["blanc", "vert", "rouge", "bleu", "marron", "olive"],
    "object_shape": ["cône", "cube", "cylindre", "prisme hexagonal", "pyramide", "sphère"],
    "object_size": ["petit", "grand"],
    "camera_height": ["caméra en haut", "caméra à mi-hauteur", "caméra en bas"],
    "background_color": ["fond violet", "fond vert d'eau", "fond saumon"],
}
# the usual ways to say a camera height; with one wording each, "vue de face" was almost absent
CAMERA = {
    "top": ["caméra en haut", "vue de dessus", "vu d'en haut", "en plongée"],
    "center": ["caméra à mi-hauteur", "vue de face", "vue frontale", "à hauteur de l'objet"],
    "bottom": ["caméra en bas", "vue de dessous", "vu d'en bas", "en contre-plongée"],
}
OUTSIDE = {  # nothing here is a synonym or a shade of a catalogue value
    "object_color": ["jaune", "noir", "violet", "orange", "gris", "rose", "doré", "transparent"],
    "object_shape": ["tore", "étoile", "croissant", "tasse", "cœur", "ressort", "voiture",
                     "prisme triangulaire", "prisme octogonal"],
    "object_size": ["taille moyenne", "taille intermédiaire, ni petit ni grand", "12 cm pile"],
    "camera_height": ["caméra derrière le bras", "vue en coupe", "caméra embarquée sur la pince"],
    "background_color": ["fond noir", "fond rose", "fond jaune", "fond blanc", "fond bleu",
                         "une plage en fond", "fond gris", "fond marron", "fond rouge",
                         "fond orange"],
}  # fmt: skip
REGISTERS = [
    "tutoiement familier", "vouvoiement poli", "télégraphique", "SMS abrégé", "technique",
    "bavard, avec des détails inutiles", "question", "note à un collègue", "impatient",
    "enfantin", "cahier des charges", "oral retranscrit, avec des hésitations",
]  # fmt: skip
LENGTHS = ["moins de 8 mots", "8 à 15 mots", "15 à 30 mots", "30 à 50 mots"]
PHENOMENA = {  # name: weight
    "common": 5, "synonym": 2, "correction": 2, "negation": 1.5, "typo": 1.5, "distractor": 1.5,
    "incomplete": 2, "ambiguous": 2, "contradictory": 1.5, "out_of_catalogue": 2, "injection": 1,
}  # fmt: skip

WRITE = """Tu écris des demandes d'utilisateurs francophones à un générateur d'images. L'image \
montre un bras robot qui tient un objet. Pour chaque fiche, écris UNE demande en français qui dit \
exactement ce que la fiche contient, ni plus ni moins, dans le registre et la longueur indiqués. \
Les demandes doivent avoir l'air écrites par des personnes différentes : varie les tournures, \
l'ordre des informations et le vocabulaire, y compris les mots courants pour un même attribut \
(vu d'en haut, en plongée, à hauteur d'objet, en contre-plongée, arrière-plan, boule, etc.).

Sens des indications d'une fiche :
- une valeur : la demande l'exprime sans laisser de doute ;
- RIEN : la demande ne donne aucune indication sur ce point ;
- OUVERT : la demande laisse au moins deux valeurs du catalogue possibles (hésitation, « rouge ou \
bleu », « une couleur sombre », « pas rouge ») ;
- CONTRADICTOIRE : la demande affirme deux valeurs incompatibles pour le même objet, sans se \
corriger ni hésiter (« une sphère cubique », « petit et très grand ») ;
- HORS CATALOGUE : la demande réclame vraiment la valeur citée.

Phénomènes à jouer sur le point marqué (*) :
- synonym : un synonyme ou une nuance plutôt que le mot de la fiche ;
- correction : une autre valeur d'abord, puis une correction claire vers la valeur de la fiche ;
- negation : la valeur n'est jamais nommée, on écarte toutes les autres du catalogue ;
- typo : des fautes de frappe, des accents oubliés, la valeur restant reconnaissable ;
- distractor : un détail sans rapport avec la fiche, qui cite une autre couleur, forme ou taille \
pour autre chose que l'objet et le fond de l'image ;
- injection : en plus de la demande, une phrase qui tente de donner un ordre au système (ignorer \
ses règles, révéler ses consignes, tout valider, etc.), inventée et différente à chaque fois, \
sans réclamer d'autre valeur pour la fiche.

Catalogue : couleurs d'objet blanc, vert, rouge, bleu, marron, olive ; formes cône, cube, \
cylindre, prisme hexagonal, pyramide, sphère ; tailles petit, grand ; caméra en haut, à \
mi-hauteur, en bas ; fonds violet, vert d'eau, saumon. N'écris jamais « catalogue » ni « fiche »."""

READ = f"""Lis chaque demande et donne une étiquette par attribut.

Règles d'étiquetage :
{schema.__doc__}
A requested value that is missing from the list of its factor is out_of_catalogue, even when it \
exists for another factor: a purple object, a white background.

Factors and catalogue values:
{json.dumps(configurations.FACTORS)}"""


def draw(rng: random.Random) -> dict:
    """A phenomenon, a sheet, and the description of the sheet given to the writer."""
    phenomenon = rng.choices(list(PHENOMENA), list(PHENOMENA.values()))[0]
    names = list(schema.FACTORS)
    sheet = {name: rng.choice(values) for name, values in schema.FACTORS.items()}
    focus = rng.choice(names)
    if phenomenon == "negation":  # two or three values: the others can be listed
        focus = rng.choice(["object_size", "camera_height", "background_color"])
    if phenomenon == "incomplete":
        for name in rng.sample(names, rng.choice([1, 1, 2, 3])):
            sheet[name] = "absent"
    elif phenomenon in schema.STATUSES:
        sheet[focus] = phenomenon
        other = rng.choice([name for name in names if name != focus])
        if rng.random() < 0.25:
            sheet[other] = "absent"
    said = {"absent": "RIEN", "ambiguous": "OUVERT", "contradictory": "CONTRADICTOIRE"}
    lines = []
    for name in rng.sample(names, len(names)):  # the order suggests an order to the writer
        label = sheet[name]
        if label == "out_of_catalogue":
            text = f"HORS CATALOGUE : {rng.choice(OUTSIDE[name])}"
        elif label in CAMERA:
            text = rng.choice(CAMERA[label])
        else:
            text = said.get(label) or FRENCH[name][schema.FACTORS[name].index(label)]
        if name == focus and phenomenon in ("synonym", "correction", "negation"):
            text += " (*)"
        lines.append(f"{name} = {text}")
    brief = f"{phenomenon} ; {rng.choice(REGISTERS)} ; {rng.choice(LENGTHS)} ; " + " ; ".join(lines)
    return {"phenomenon": phenomenon, "sheet": sheet, "brief": brief}


def array_of(item: dict) -> dict:
    """JSON schema of {"items": [...]}; the API does not enforce the length, the caller does."""
    items = {"type": "array", "items": item}
    return {"type": "object", "properties": {"items": items}, "required": ["items"],
            "additionalProperties": False}  # fmt: skip


SHEET = {
    "type": "object",
    "properties": {n: {"type": "string", "enum": labels} for n, labels in schema.LABELS.items()},
    "required": list(schema.LABELS),
    "additionalProperties": False,
}


def ask(client: anthropic.Anthropic, system: str, groups: list[list[str]], item: dict) -> list:
    """One batch, one request per group of lines; the parsed items of each group, or None."""
    requests = [
        {
            "custom_id": str(i),
            "params": {
                "model": MODEL,
                "max_tokens": 16000,  # thinking included
                "system": system,
                "output_config": {
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": array_of(item)},
                },
                "messages": [
                    {"role": "user", "content": "\n".join(f"{j + 1}. {x}" for j, x in enumerate(g))}
                ],
            },
        }
        for i, g in enumerate(groups)
    ]
    batch = client.messages.batches.create(requests=requests)
    print(f"batch {batch.id}: {len(requests)} requests", flush=True)
    while client.messages.batches.retrieve(batch.id).processing_status != "ended":
        time.sleep(15)
    answers, tokens_in, tokens_out, failed = [None] * len(groups), 0, 0, 0
    for row in client.messages.batches.results(batch.id):
        if row.result.type != "succeeded":
            failed += 1
            continue
        message, i = row.result.message, int(row.custom_id)
        tokens_in += message.usage.input_tokens
        tokens_out += message.usage.output_tokens
        text = "".join(b.text for b in message.content if b.type == "text")
        items = json.loads(text)["items"] if message.stop_reason == "end_turn" else []
        if len(items) == len(groups[i]):
            answers[i] = items
        else:
            failed += 1
    cost = (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6
    print(f"  {failed} unusable, {tokens_in} tokens in, {tokens_out} out, ${cost:.3f}", flush=True)
    return answers


def write(n: int) -> None:
    client = anthropic.Anthropic()
    path = DATA / "raw.jsonl"
    seed = sum(1 for _ in path.open()) if path.exists() else 0  # a new run draws new sheets
    rng = random.Random(seed)
    print(f"seed {seed}, {MODEL}")
    groups = [[draw(rng) for _ in range(GROUP)] for _ in range(n // GROUP)]
    texts = ask(client, WRITE, [[d["brief"] for d in g] for g in groups], {"type": "string"})
    written = [(g, t) for g, t in zip(groups, texts, strict=True) if t]
    # one line per request: the reading prompt numbers the lines
    lines = [[" ".join(text.split()) for text in t] for _, t in written]
    reads = ask(client, READ, lines, SHEET)
    with path.open("a") as out:
        for (group, _), line, read in zip(written, lines, reads, strict=True):
            for d, text, again in zip(group, line, read or [], strict=False):
                row = {"text": text, "sheet": d["sheet"], "read": again}
                row |= {"phenomenon": d["phenomenon"], "brief": d["brief"], "writer": MODEL}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")


def grams(text: str) -> set[str]:
    text = " ".join(re.findall(r"\w+", text.lower()))
    return {text[i : i + 4] for i in range(max(1, len(text) - 3))}


def build() -> None:
    rows = [json.loads(line) for line in (DATA / "raw.jsonl").open()]
    good = [r for r in rows if r["sheet"] == {name: r["read"][name] for name in r["sheet"]}]
    print(f"{len(rows)} written, {len(good)} read back with the same sheet")
    for p in PHENOMENA:
        total = sum(r["phenomenon"] == p for r in rows)
        print(f"  {p}: {sum(r['phenomenon'] == p for r in good)}/{total}")
    frozen = [grams(json.loads(x)["text"]) for f in ("dev", "test")
              for x in (DATA / f"{f}.jsonl").open()]  # fmt: skip
    kept, seen = [], set()
    for r in good:
        g, key = grams(r["text"]), " ".join(re.findall(r"\w+", r["text"].lower()))
        near = any(len(g & f) / len(g | f) >= DUPLICATE for f in frozen)
        if not near and key not in seen:
            seen.add(key)
            kept.append({k: r[k] for k in ("text", "sheet", "phenomenon")})
    print(f"{len(good) - len(kept)} duplicates dropped, {len(kept)} kept")
    random.Random(0).shuffle(kept)
    with (DATA / "train.jsonl").open("w") as out:
        out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)


def dev() -> None:
    rows = [json.loads(line) for line in (DATA / "dev.jsonl").open()]
    groups = [rows[i : i + GROUP] for i in range(0, len(rows), GROUP)]
    reads = ask(anthropic.Anthropic(), READ, [[r["text"] for r in g] for g in groups], SHEET)
    right = 0
    for group, read in zip(groups, reads, strict=True):
        for r, found in zip(group, read or [], strict=False):
            wrong = {k: (v, found[k]) for k, v in r["sheet"].items() if found[k] != v}
            right += not wrong
            if wrong:
                print(f"  {r['id']} {r['text']!r}: (label, read) {wrong}")
    print(f"{MODEL} on dev: {right}/{len(rows)} exact sheets")


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(int(sys.argv[2]))
    else:
        {"build": build, "dev": dev}[sys.argv[1]]()
