"""Lexical baseline: a French request -> a sheet, with keyword lists and a few regular expressions.

No model, no training. It is the non-AI baseline of the evaluation and the last fallback of the
cascade. It follows the labelling rules of multi_llm/schema.py in the simplest way that works:
the mentions of each factor are collected in the text; none gives "absent", two values joined by
"ou" give "ambiguous", two values with a correction word give the last one, two values without
one give "contradictory", a term outside the catalogue gives "out_of_catalogue".

Run: python multi_llm/rules.py "Un cube rouge, petit, vu de dessus, fond violet"
"""

import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from multi_llm import schema  # noqa: E402

OOC = "out_of_catalogue"
CORRECTION = r"\b(non|plutot|en fait|finalement|enfin|corrige|pardon|je veux dire)\b"
NEGATION = r"\b(pas|ni|sans|jamais)\b[^,.;]{0,14}$"
# per factor: label -> regular expression on lower-case text without accents; "?" is the
# pattern for terms outside the catalogue
LEXICON = {
    "object_color": {
        "white": r"blanc|blanche",
        "green": r"vert|verte",
        "red": r"rouge",
        "blue": r"bleu|bleue",
        "brown": r"marron|brun|brune",
        "olive": r"olive|kaki",
        "?": r"jaune|noir|noire|orange|rose|violet|violette|gris|grise|dore|argent",
    },
    "object_shape": {
        "cone": r"cone|conique",
        "cube": r"cube|cubique",
        "cylinder": r"cylindre|cylindrique",
        "hexagonal prism": r"prisme|hexagonal\w*|hexagone",
        "pyramid": r"pyramide|pyramidal\w*",
        "sphere": r"sphere|spherique|boule|ballon|globe",
        "?": r"tore|torus|etoile|ellipsoide|anneau|donut|ovoide|losange|pave|ovale",
    },
    "object_size": {
        "small": r"petit\w*|modeste|mini|minuscule|reduit\w*",
        "large": r"grand\w*|gd|large|gabarit large|gros|grosse|enorme|geant\w*|imposant\w*",
        "?": r"moyen\w*|intermediaire|taille normale|standard",
    },
    "camera_height": {
        "top": r"en haut|par le haut|du haut|de haut|dessus|plongee|plongeante|aerien\w*|zenith",
        "center": r"centre\w*|de face|frontale|mi.hauteur|hauteur d.?(?:oeil|objet)|a hauteur"
                  r"|niveau",
        "bottom": r"en bas|par le bas|basse|bas|du bas|dessous|contre.?plongee|ras du sol",
        "?": r"de cote|de profil|lateral\w*|oblique|diagonale|45 degres|coin",
    },
    "background_color": {
        "purple": r"violet\w*|mauve|pourpre",
        "sea green": r"vert d.?eau|vert eau|turquoise|vert|verte",
        "salmon": r"saumon",
        "?": r"noir\w*|rose|jaune|blanc\w*|orange|rouge|bleu\w*|marron|gris\w*|brun\w*",
    },
}
BACKGROUND = (r"\b(?:fond|arriere.plan|decor)\b[^,.;]*"
              r"|\bsur (?:un |une )?(?:violet|mauve|saumon|turquoise)")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower().replace("œ", "oe"))
    return "".join(c for c in text if not unicodedata.combining(c))


def split_background(text: str) -> tuple[str, str]:
    """(text without the background phrase, background phrase); '' when there is none."""
    match = re.search(BACKGROUND, text)
    if not match:
        return text, ""
    return text[: match.start()] + " " + text[match.end():], match.group()


def mentions(text: str, patterns: dict[str, str]) -> list[tuple[int, str, bool]]:
    """(position, label, negated) of every lexicon hit, in text order."""
    hits = []
    for label, pattern in patterns.items():
        for m in re.finditer(rf"\b(?:{pattern})\b", text):
            negated = bool(re.search(NEGATION, text[max(0, m.start() - 16): m.start()]))
            hits.append((m.start(), label, negated))
    return sorted(hits)


def read_field(text: str, name: str) -> str:
    patterns = LEXICON[name]
    text = re.sub(r"\bvert (?:olive|kaki)\b", "olive", text)  # a shade, not two colours
    if name == "camera_height":  # "contre-plongee" must not match "plongee"
        text = re.sub(r"contre.?plongee", " en bas ", text)
    hits = mentions(text, patterns)
    positives = [(p, label) for p, label, neg in hits if not neg]
    negatives = {label for _, label, neg in hits if neg}
    labels = list(dict.fromkeys(label for _, label in positives))
    if not labels and not negatives:
        return "absent"
    if not labels:  # only negations: what is left of the catalogue
        left = [v for v in schema.FACTORS[name] if v not in negatives]
        return left[0] if len(left) == 1 else "ambiguous"
    if "?" in labels:
        return OOC
    if len(labels) == 1:
        return labels[0]
    first, last = positives[0][0], positives[-1][0]
    if re.search(r"\bou\b", text[first:last]):
        return "ambiguous"
    if re.search(CORRECTION, text[first:last]):
        return positives[-1][1]
    return "contradictory"


def predict(text: str) -> dict[str, str]:
    text = normalise(text)
    body, background = split_background(text)
    sheet = {}
    for name in schema.FACTORS:
        sheet[name] = read_field(background if name == "background_color" else body, name)
    schema.check(sheet)
    return sheet


if __name__ == "__main__":
    print(predict(" ".join(sys.argv[1:])))
