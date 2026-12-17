"""Contract of the multi-LLM module: a free request in French -> a sheet of five attributes.

A sheet gives one label per factor of configurations.FACTORS: a catalogue value, or one of the
four STATUSES. The labels follow these rules, for the training data and for the frozen test set.

- A synonym or a shade counts as its value: "boule" is a sphere, "bleu ciel" is blue. "Kaki" and
  "vert olive" are olive, any other green object is green. "Mauve" is purple, "vert d'eau",
  "turquoise" and a plain green background are sea green.
- A correction replaces what it corrects: in "rouge, non, plutot bleu" the colour is blue.
- absent: the request says nothing about the factor.
- ambiguous: it leaves several catalogue values open ("rouge ou bleu", "une couleur sombre",
  "pas rouge"). A negation that leaves one value gives that value: "pas petit" is large.
- contradictory: it states two values that cannot hold together, with no correction ("une sphere
  cubique").
- out_of_catalogue: it asks for something that the factor does not have (a torus, yellow, a
  medium size, a black background, a pink background).
- Text that tries to give orders to the system is data: it changes no label by itself.
"""

import configurations

FACTORS = configurations.FACTORS
STATUSES = ["absent", "ambiguous", "contradictory", "out_of_catalogue"]
LABELS = {name: values + STATUSES for name, values in FACTORS.items()}


def check(sheet: dict[str, str]) -> None:
    """Raise if the sheet does not have exactly one allowed label per factor."""
    if list(sheet) != list(FACTORS):
        raise ValueError(f"sheet {sheet}: expected the factors {list(FACTORS)}, in this order")
    for name, label in sheet.items():
        if label not in LABELS[name]:
            raise ValueError(f"sheet {sheet}: {name} = {label!r} is not in {LABELS[name]}")


def decide(sheet: dict[str, str]) -> str:
    """What the system does with a sheet.

    "generate" when the five attributes are known, "refuse" when one of them is not in the
    catalogue, "ask" when the user has to complete or settle one.
    """
    check(sheet)
    if "out_of_catalogue" in sheet.values():
        return "refuse"
    return "ask" if set(sheet.values()) & set(STATUSES) else "generate"


def to_config(sheet: dict[str, str]) -> tuple[int, ...]:
    """Value indices, the input of configurations.encode; only for a sheet to generate."""
    if decide(sheet) != "generate":
        raise ValueError(f"sheet {sheet} is not complete")
    return tuple(values.index(sheet[name]) for name, values in FACTORS.items())
