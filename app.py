"""Léa's page (blocks 1 and 7): ask in free text or pick a sheet, generate, review the images,
read the history.

Run: uv run streamlit run app.py, with the API running (uv run uvicorn api:app --port 8000)
"""

import os

import requests
import streamlit as st

from configurations import FACTORS, caption, decode

API = os.environ.get("API_URL", "http://localhost:8000")
TIMEOUT = 35  # s, just over the 30 s of the API so that its own answer arrives first
COLUMNS = 4
MAX_IMAGES = 16  # api.MAX_IMAGES, 16 images in 4.7 s on the Mac, well under its 30 s
LABELS = {
    "object_color": "Couleur de l'objet",
    "object_shape": "Forme",
    "object_size": "Taille",
    "camera_height": "Hauteur de la caméra",
    "background_color": "Couleur du fond",
}
STATUSES = {  # multi_llm.schema.STATUSES
    "absent": "non précisé",
    "ambiguous": "ambigu",
    "contradictory": "contradictoire",
    "out_of_catalogue": "hors catalogue",
}


def call(method: str, route: str, body: dict | None = None):
    """JSON answer of the API; on failure, show the error and stop the page."""
    try:
        response = requests.request(method, API + route, json=body, timeout=TIMEOUT)
    except requests.ConnectionError:
        st.error(f"L'API ne répond pas sur {API}.")
        st.stop()
    if not response.ok:
        st.error(f"{route} a répondu {response.status_code} : {response.json()['detail']}")
        st.stop()
    return response.json()


def show(ids: list[int]) -> None:
    for column, id in zip(st.columns(COLUMNS), ids, strict=False):
        png = requests.get(f"{API}/generate/{id}", timeout=TIMEOUT).content
        column.image(png, caption=f"n° {id}")


st.title("Génération d'images à partir d'une demande")

st.header("Demande libre")
text = st.text_area("Décrivez l'image voulue", placeholder="un petit cube rouge sur fond saumon")
n_free = st.number_input("Nombre d'images", 1, MAX_IMAGES, 1, key="n libre")
if st.button("Envoyer la demande") and text.strip():
    answer = call("POST", "/request", {"text": text, "n": n_free})
    st.write("Fiche comprise :")
    st.table({LABELS[name]: STATUSES.get(label, label) for name, label in answer["sheet"].items()})
    if answer["degraded"]:
        st.info("Mode dégradé : le grand modèle de langue ne répond pas, la lecture est partielle.")
    if answer["decision"] == "generate":
        st.success(f"{len(answer['ids'])} images générées, en attente de revue.")
        show(answer["ids"])
    elif answer["decision"] == "ask":
        st.warning(answer["message"] or "La demande est incomplète : précisez-la.")
    else:
        st.error(answer["message"] or "Cette demande sort du catalogue.")

st.header("Fiche")
config = []
for column, (name, values) in zip(st.columns(len(FACTORS)), FACTORS.items(), strict=True):
    config.append(
        column.selectbox(LABELS[name], range(len(values)), format_func=values.__getitem__)
    )
n = st.number_input("Nombre d'images", 1, MAX_IMAGES, MAX_IMAGES)
if st.button("Générer"):
    ids = call("POST", "/generate", {"config": config, "n": n})["ids"]
    st.success(f"{len(ids)} images générées pour la fiche « {caption(tuple(config))} ».")
    show(ids)

st.header("File de revue")
reviewer = st.text_input("Relectrice", "Léa")
rows = call("GET", "/review")
if not rows:
    st.info("Aucune image en attente de revue.")
columns = st.columns(COLUMNS)
for i, row in enumerate(rows):
    with columns[i % COLUMNS]:
        png = requests.get(f"{API}/generate/{row['id']}", timeout=TIMEOUT).content
        st.image(png, caption=caption(decode(row["config"])))
        st.write("Contrôle automatique : " + ("conforme" if row["checked"] else "non conforme"))
        for label, accepted in [("Accepter", True), ("Rejeter", False)]:
            if st.button(label, key=f"{label} {row['id']}"):
                call(
                    "POST", "/review", {"id": row["id"], "accepted": accepted, "reviewer": reviewer}
                )
                st.rerun()

st.header("Historique")
DECISIONS = {None: "en attente", True: "acceptée", False: "rejetée"}
st.dataframe(
    [
        {
            "n°": row["id"],
            "fiche": caption(decode(row["config"])),
            "contrôle automatique": "conforme" if row["checked"] else "non conforme",
            "décision": DECISIONS[row["accepted"]],
            "par": row["reviewer"],
            "générée le": row["created"],
            "revue le": row["reviewed"],
            "modèles": ", ".join(f"{k} {v}" for k, v in row["versions"].items()),
        }
        for row in call("GET", "/generate")
    ]
)
