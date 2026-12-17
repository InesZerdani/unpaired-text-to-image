# Générer une image à partir d'un texte sans paires annotées

Projet fil rouge du cours Gen AI, MSc2 AI, ECE Paris.

Deux encodeurs JEPA sont entraînés séparément, l'un sur les photos de MPI3D-real, l'autre sur des descriptions texte de ses 648 configurations. Leurs espaces sont appariés par leur seule géométrie, avec 18 images étiquetées à la main (les ancres). Un modèle de diffusion conditionné génère ensuite la photo d'une description. Le système ne reçoit aucune autre paire image-texte.

## Documents

- Résultats et démarche expérimentale : [docs/03_demarche_experimentale.pdf](docs/03_demarche_experimentale.pdf) (source `docs/03_demarche_experimentale.tex`)
- Note de cadrage : [docs/02_cadrage_metier_roi_architecture.pdf](docs/02_cadrage_metier_roi_architecture.pdf) (source `docs/02_cadrage_metier_roi_architecture.tex`)
- Hypothèses financières de la note de cadrage : `docs/02_hypotheses_roi.csv` et `docs/02_seuils_roi.csv`, produits par `docs/roi.py`

## Méthode

1. Données. MPI3D-real : 1 036 800 photos 64×64. Une configuration fixe cinq facteurs (6 couleurs, 6 formes, 2 tailles, 3 hauteurs de caméra, 3 fonds) ; les deux autres facteurs sont les angles du bras (40×40 positions). 65 configurations sont retirées de tous les entraînements et servent de test (`dataset.held_out`, graine 0).
2. Encodeurs. Deux JEPA de dimension 32 (objectif LeJEPA, arXiv:2511.08544). Une paire positive relie une configuration à une configuration voisine, tirée selon un noyau commun aux deux modalités (`neighbours.py`).
3. Appariement. La permutation entre les 583 configurations d'entraînement des deux espaces est cherchée par affectation quadratique des matrices de Gram (solveur FAQ), les ancres fixées, puis affinée par Procrustes et affectation linéaire (`alignment.py`).
4. Carte texte vers image. Un perceptron ajusté sur les paires retrouvées (`mapping.py`).
5. Génération. DDPM à 1000 pas conditionné par l'embedding image, guidance sans classifieur de poids 2 (`diffusion.py`).
6. Mesure. Un classifieur d'attributs entraîné sur les photos réelles lit les images générées (`classifier.py`).

## Résultats

Mesures sur les 65 configurations de test, jamais vues à l'entraînement. Le détail, les essais abandonnés et les limites sont dans le document de résultats.

| Mesure | Valeur |
|---|---|
| Configurations non ancrées correctement appariées, 18 ancres, moyenne ± écart-type sur 20 tirages | 95,9 ± 0,5 % (encodeur texte de graine 1), 88,8 ± 3,0 % (graine 0) |
| Idem sans ancre | 0,1 % |
| Images générées dont les cinq attributs sont ceux de la description, U-Net 32 canaux, 4160 images | 76,3 % |
| Idem, U-Net 64 canaux, 260 images | 87,3 % |
| Idem, U-Net 32 canaux conditionné par le vrai embedding image (borne du modèle), 260 images | 79,6 % |
| Temps pour 16 images, U-Net 32 canaux, un GPU GB10 | 9,4 à 9,6 s |

Trois hypothèses de la note de cadrage ne sont pas tenues. Cinq ancres ne suffisent pas sur des encodeurs appris, et des ancres tirées au hasard font aussi bien que des ancres choisies comme base du groupe de symétrie. Ajouter les images générées à l'entraînement du classifieur ne change pas son exactitude au-delà de l'écart entre deux graines (H1). Générer 16 images prend plus de 3 s (H2).

![Photos réelles (colonne de gauche) et images générées pour douze configurations de test](docs/03_images_generees.png)

## Code

Un fichier par étape, à la racine.

| Fichier | Rôle |
|---|---|
| `configurations.py` | les 648 configurations, leur index et leur description canonique |
| `geometry.py` | embedding one-hot de référence et matrice de distances |
| `dataset.py` | chargement de MPI3D-real, vues, configurations de test |
| `paraphrases.py` | grammaire de paraphrases des descriptions, vocabulaire |
| `neighbours.py` | noyau des paires positives (un graphe par facteur) et son embedding spectral |
| `text_jepa.py`, `image_jepa.py` | les deux encodeurs |
| `control.py` | contrôle : deux graines de l'encodeur texte sont appariées entre elles |
| `alignment.py` | appariement sans paires avec ancres, audit des symétries du catalogue |
| `mapping.py` | carte de l'espace texte vers l'espace image |
| `diffusion.py` | DDPM conditionné |
| `classifier.py` | classifieur d'attributs |
| `generate.py` | chaîne complète sur les configurations de test, avec mesure par le classifieur |
| `anchors.py` | score d'appariement selon le nombre et le choix des ancres |
| `storage.py`, `api.py`, `app.py` | stockage SQLite, API FastAPI, interface Streamlit |

## Reproduire

Environnement (Python et dépendances figés par `uv.lock`) :

```
uv sync
uv run ruff check .
uv run pytest
```

Données : `mpi3d_real.npz`, 12,7 Go, source, licence et empreinte SHA-256 dans [data/MANIFEST.md](data/MANIFEST.md). Chaque script prend le chemin du fichier par `--data`.

Entraînements, avec le nombre de pas utilisé pour les résultats ci-dessus :

```
uv run python text_jepa.py --steps 100000 --seed 1 --out checkpoints/text_jepa_1.pt
uv run python image_jepa.py --steps 100000
uv run python classifier.py --steps 50000
uv run python diffusion.py --steps 300000
uv run python diffusion.py --steps 200000 --channels 64 --out checkpoints/diffusion_64.pt
```

Contrôle de l'appariement entre deux graines de l'encodeur texte :

```
uv run python text_jepa.py --steps 100000 --seed 0 --out checkpoints/text_jepa_0.pt
uv run python control.py checkpoints/text_jepa_0.pt checkpoints/text_jepa_1.pt
```

Génération et mesure sur les configurations de test :

```
uv run python generate.py --text checkpoints/text_jepa_1.pt --n 64 --out checkpoints/generated.npz
uv run python generate.py --text checkpoints/text_jepa_1.pt --n 4 --diffusion checkpoints/diffusion_64.pt
```

Score d'appariement selon le nombre d'ancres (20 tirages par condition) :

```
uv run python anchors.py --text checkpoints/text_jepa_1.pt
```

Classifieur avec les images générées (H1) :

```
uv run python classifier.py --steps 50000 --generated checkpoints/generated.npz --out checkpoints/classifier_e2.pt
```

Figures du document de résultats, à partir des fichiers de `docs/data` : `cd docs && uv run figures.py`.

API et interface. L'API lit dans `checkpoints/` les fichiers `text_jepa_1.pt`, `image_jepa.pt`, `diffusion_64.pt` et `classifier.pt` produits ci-dessus. Avec le U-Net 64 canaux, une génération est limitée à 4 images pour tenir dans les 30 s de l'API (17 s sur un Mac M-series) :

```
uv run uvicorn api:app --port 8000
uv run streamlit run app.py
```

Avant la première génération, `/align` écrit `checkpoints/mapping.pt` (18 ancres, configurations de test exclues). Cette route lit MPI3D-real au chemin `DATA` de `api.py`. Sur une machine sans le jeu de données, copier le `mapping.pt` produit sur une machine qui l'a :

```
curl -X POST localhost:8000/align -H 'Content-Type: application/json' -d '{}'
```

Matériel utilisé : deux stations NVIDIA DGX Spark (un GPU GB10 chacune). Les modèles des résultats ci-dessus ont été entraînés sans moyenne glissante des poids ; `diffusion.py` en applique une depuis. Les données et les checkpoints ne sont pas dans le dépôt.
