# Générer une image à partir d'un texte sans paires annotées

Projet fil rouge, MSc2 AI, ECE Paris. Il couvre les deux modules du cours :

- J1, Generative AI and Diffusion Models : la chaîne de génération d'images (fichiers à la racine).
- J2, Multi-LLM Architectures and Eco-Responsible AI : la lecture d'une demande libre par une cascade de modèles de langage, sa mesure en énergie et son exploitation (`multi_llm/`, `ops/`).

Deux encodeurs JEPA sont entraînés séparément, l'un sur les photos de MPI3D-real, l'autre sur des descriptions texte de ses 648 configurations. Leurs espaces sont appariés par leur seule géométrie, avec 18 images étiquetées à la main (les ancres). Un modèle de diffusion conditionné génère ensuite la photo d'une description. Le système ne reçoit aucune autre paire image-texte. Devant cette chaîne, une cascade de deux modèles de langage lit la demande écrite librement en français et décide de générer, de poser une question ou de refuser.

## Documents

- Rapport final : [docs/04_rapport_final.pdf](docs/04_rapport_final.pdf)
- One-pager : [docs/05_one_pager.pdf](docs/05_one_pager.pdf)
- Présentation et texte de l'oral : [docs/06_presentation.pdf](docs/06_presentation.pdf), [docs/07_texte_oral.pdf](docs/07_texte_oral.pdf)
- Démarche expérimentale de novembre, avec les essais abandonnés : [docs/03_demarche_experimentale.pdf](docs/03_demarche_experimentale.pdf)
- Note de cadrage métier et ROI : [docs/02_cadrage_metier_roi_architecture.pdf](docs/02_cadrage_metier_roi_architecture.pdf), hypothèses dans `docs/02_hypotheses_roi.csv`, calcul dans `docs/roi.py`
- Poids des modèles : <https://huggingface.co/Scarbote/unpaired-text-to-image>

## Méthode

J1, de la description à l'image :

1. Données. MPI3D-real, licence CC BY 4.0 : 1 036 800 photos 64×64. Une configuration fixe cinq facteurs (6 couleurs, 6 formes, 2 tailles, 3 hauteurs de caméra, 3 fonds) ; les deux autres facteurs sont les angles du bras. 65 configurations sont retirées de tous les entraînements et servent de test (`dataset.held_out`, graine 0).
2. Encodeurs. Deux JEPA de dimension 32 (objectif LeJEPA, arXiv:2511.08544), un par modalité (`text_jepa.py`, `image_jepa.py`).
3. Appariement. La permutation entre les 583 configurations d'entraînement des deux espaces est cherchée par affectation quadratique (solveur FAQ) avec les ancres fixées, puis affinée par Procrustes et affectation linéaire (`alignment.py`).
4. Filtre d'accord. L'appariement est refait avec un second encodeur texte d'une autre graine. Seules les paires trouvées par les deux sont gardées.
5. Carte texte vers image. Un perceptron ajusté sur les paires gardées (`mapping.py`).
6. Génération. U-Net conditionné, deux blocs par niveau et attention, guidance sans classifieur de poids 2, échantillonneur DDIM à 50 pas (`diffusion.py`).
7. Mesure. Un juge, classifieur d'attributs entraîné à part sur les photos réelles, lit les images générées (`evaluate.py`). Un autre classifieur vérifie les images dans l'API.

J2, de la demande à la décision :

1. Contrat. Une demande devient une fiche de cinq champs. Chaque champ prend une valeur du catalogue ou `absent`, `ambiguous`, `contradictory`, `out_of_catalogue`. La fiche donne la décision : générer, demander une précision, refuser (`multi_llm/schema.py`).
2. Petit modèle. Qwen3.5-0.8B affiné sur 22 594 demandes. Une seule passe lit les cinq champs, et la confiance est la plus petite probabilité des cinq (`multi_llm/small_lm.py`).
3. Grand modèle. Qwen4-35B-A3B servi par llama.cpp, appelé seulement quand la confiance du petit modèle passe sous un seuil réglé sur la série de réglage (`multi_llm/cascade.py`).
4. Secours. Si le grand modèle ne répond pas, la réponse du petit modèle est gardée, sans génération en cas de doute. Sans petit modèle, des règles lexicales répondent (`multi_llm/rules.py`). Les deux cas sont marqués `degraded`.

## Résultats

Toutes les valeurs sont mesurées, sauf mention. Le détail, les intervalles et les limites sont dans le rapport final.

J1, 65 configurations de test jamais vues, 64 images chacune (4 160 images), un tirage d'ancres :

| Modèle | Images dont les cinq attributs sont justes | Distance de Fréchet aux photos réelles (plancher 212) |
|---|---|---|
| U-Net 32 canaux, DDPM 1000 pas (novembre) | 81,1 % | 1720 |
| U-Net 64 canaux, DDIM 50 pas, toutes les paires | 90,6 % | 1791 |
| Idem avec le filtre d'accord | 94,1 % | 1689 |
| **Deux blocs et attention, filtre d'accord (`d64_b2a_cos.pt`, modèle retenu)** | **96,8 %** | **494** |
| Idem conditionné par les vraies paires (borne du modèle) | 97,9 % | 501 |
| 128 canaux, 100 M de paramètres, entraîné sur une H100 louée | 94,6 % | 497 |

Le juge donne 98,3 % sur les photos réelles. Le modèle quatre fois plus gros n'est pas meilleur : résultat négatif. Une demande de 16 images, génération et vérification, prend 2,24 s au 95ᵉ centile sur un GPU GB10 et 0,034 Wh de GPU (`ops/results/generation_cost.jsonl`).

![Photo réelle, puis les quatre premières images de trois modèles, pour dix configurations de test](docs/04_images_generees.png)

J2, 150 demandes de test gelées, un seul passage, les deux modèles sur un GPU GB10 :

| Système | Fiches exactes | Latence P50 / P95 | Appels au grand modèle | Énergie GPU par demande |
|---|---|---|---|---|
| Règles lexicales, sans IA | 121 (80,7 %) | < 1 ms | 0 | 0 |
| Petit modèle non affiné | 8 (5,3 %) | 118 / 119 ms | 0 | 0,0014 Wh |
| B0, petit modèle affiné seul | 145 (96,7 %) | 19 / 20 ms | 0 | 0,00018 Wh |
| B1, grand modèle seul | 135 (90,0 %) | 1021 / 1209 ms | 100 % | 0,0112 Wh |
| V2, cascade | 146 (97,3 %) | 19 / 23 ms | 2,7 % | 0,00050 Wh |
| V2 optimisée, cache de préfixe du serveur | 146 (97,3 %) | 19 / 23 ms | 2,7 % | 0,00038 Wh |

La cascade lit mieux que le grand modèle seul (test de McNemar, p = 0,007) pour environ 23 fois moins d'énergie GPU (calculé). Elle ne gagne qu'une demande sur le petit modèle seul, ce qui n'est pas significatif. L'énergie vient du compteur du GPU, qui sous-estime la consommation de la machine. Les demandes de test et d'entraînement ont été écrites par des modèles, pas par des utilisateurs. La boucle sur les couches 12 à 15 du petit modèle ne donne pas de gain démontré (143 à 145 fiches exactes selon la variante).

Preuves : `results/` (une mesure d'images par fichier), `multi_llm/results/` (seuil, test, traces réelles d'escalade, de question, de refus, de panne et de reprise), `ops/results/` (incident, alerte, charge, rollback, coût d'une génération).

## Lancer

Environnement, Python et dépendances figés par `uv.lock` :

```
uv sync
uv run ruff check .
uv run pytest
```

Poids. Ils ne sont pas dans le dépôt. Les télécharger dans `checkpoints/` :

```
uvx --from huggingface_hub hf download Scarbote/unpaired-text-to-image --local-dir checkpoints
```

API et interface. Les réglages sont dans `.env.example` (aucun secret). `DIFFUSION_VERSION=candidate` sert le modèle retenu, `stable` le précédent :

```
DIFFUSION_VERSION=candidate uv run uvicorn api:app --port 8000
uv run streamlit run app.py
```

Demande libre avec le petit modèle affiné (dépendance `transformers` du groupe `llm`, poids de base téléchargés au premier appel). Sans `LARGE_URL` joignable, la cascade répond avec le petit modèle seul et le signale :

```
SMALL_MODEL_DIR=checkpoints/small_lm LARGE_URL=http://127.0.0.1:8030 DIFFUSION_VERSION=candidate \
  uv run --group llm uvicorn api:app --port 8000
curl -X POST localhost:8000/request -H 'Content-Type: application/json' \
  -d '{"text": "un grand cube rouge vu d en haut sur fond violet", "n": 4}'
```

Docker, sur la machine locale seulement (API, interface et tableau de bord) :

```
cp .env.example .env
docker compose up -d --build
```

Exploitation : `/health`, `/ready`, `/metrics`, journal JSON avec un identifiant par demande.

```
uv run python ops/smoke.py --url http://127.0.0.1:8000
uv run python ops/alert.py --log data/api.jsonl
uv run streamlit run ops/dashboard.py -- --log data/api.jsonl --alerts data/alerts.jsonl
uv run python ops/incident.py
uv run python ops/rollback.py
```

Les essais de charge et d'incident ne visent que la machine locale.

## Reproduire les mesures

Données : `mpi3d_real.npz`, 12,7 Go, source, licence et empreinte dans [data/MANIFEST.md](data/MANIFEST.md). Chaque script prend son chemin par `--data`. Les entraînements ont tourné sur deux stations NVIDIA DGX Spark (GPU GB10) et sur une H100 louée.

Encodeurs, classifieur et juge :

```
uv run python text_jepa.py --steps 100000 --seed 1 --out checkpoints/text_jepa_1.pt
uv run python text_jepa.py --steps 100000 --seed 0 --out checkpoints/text_jepa_0.pt
uv run python image_jepa.py --steps 100000
uv run python classifier.py --steps 50000
uv run python classifier.py --steps 50000 --judge --out checkpoints/judge.pt
```

Modèle de diffusion retenu, puis génération et mesure sur les configurations de test :

```
uv run python diffusion.py --steps 150000 --channels 64 --blocks 2 --attention --condition mean \
  --schedule cosine --bf16 --out checkpoints/d64_b2a_cos.pt
uv run python generate.py --text checkpoints/text_jepa_1.pt --agree checkpoints/text_jepa_0.pt \
  --diffusion checkpoints/d64_b2a_cos.pt --n 64 --steps 50 --out generated.npz
uv run python evaluate.py generated.npz --judge checkpoints/judge.pt --json results/run.json
```

`--oracle` remplace l'appariement par les vraies paires. `anchors.py` et `control.py` refont les mesures d'appariement de novembre.

Carte de l'API, sur une machine qui a le jeu de données (sinon le `mapping.pt` téléchargé suffit) :

```
curl -X POST localhost:8000/align -H 'Content-Type: application/json' -d '{}'
```

Données et modèles de langage. `make_data.py` demande un accès à l'API Claude, donné par l'environnement et jamais écrit dans le dépôt :

```
uv run multi_llm/make_data.py write 20000
uv run multi_llm/make_data.py build
uv run --group llm python multi_llm/small_lm.py train out=runs/r2 loops=2 epochs=2
uv run --group llm python multi_llm/evaluate_cascade.py dev model=runs/r2
uv run --group llm python multi_llm/evaluate_cascade.py test model=runs/r2
uv run --group llm python multi_llm/evaluate_cascade.py traces model=runs/r2
```

Coût d'une génération, sur une machine avec un GPU NVIDIA :

```
uv run python ops/generation_cost.py --diffusion checkpoints/d64_b2a_cos.pt --steps 50 --n 16
```

## Code

| Fichier | Rôle |
|---|---|
| `configurations.py`, `geometry.py`, `dataset.py`, `paraphrases.py`, `neighbours.py` | catalogue, données, descriptions, paires positives |
| `text_jepa.py`, `image_jepa.py` | les deux encodeurs |
| `alignment.py`, `mapping.py`, `anchors.py`, `control.py` | appariement sans paires, carte texte vers image, études des ancres |
| `diffusion.py`, `generate.py` | U-Net conditionné, DDPM et DDIM, chaîne complète sur le test |
| `classifier.py`, `evaluate.py` | classifieur d'attributs, juge et distance de Fréchet |
| `storage.py`, `api.py`, `app.py` | stockage SQLite, API FastAPI, interface Streamlit |
| `multi_llm/schema.py`, `rules.py`, `small_lm.py`, `cascade.py` | contrat de la fiche, règles, petit modèle, cascade |
| `multi_llm/make_data.py`, `evaluate_cascade.py`, `multi_llm/data/` | jeux de demandes, évaluation, séries gelées |
| `ops/` | alerte, tableau de bord, incident, charge, rollback, coût d'une génération |
| `Dockerfile`, `compose.yaml`, `.github/workflows/ci.yml` | image, services, intégration continue |

## Contributions

| Membre | Rôle | Traces |
|---|---|---|
| Philémon Vittet | méthode, expériences J1 et J2, code, mesures | commits `7285562` (diffusion), `2eec72a` (multi_llm), `e2b8cfd` (exploitation) et l'historique du dépôt |
| Ines Zerdani | baseline et évaluation | PR #1 (`1e2c00a`), PR #4 (baseline E1, non fusionnée) |
| Sidi Hamadi | cadrage métier, business case et ROI | PR #2 (`63ffe2f`) |
| Patrick Yvan Eyike | industrialisation et impact environnemental | PR #3 (`b88c0d8`) |
