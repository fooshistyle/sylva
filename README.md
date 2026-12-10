# Sylva

*Photographiez un arbre, découvrez son espèce, repérez les envahissantes.*

Projet de certification Alyra, RNCP38616 (blocs 03 et 05), Lionel Duport, promotion Marie-Curie.

**Application en ligne : https://fooshi-sylva.hf.space**

Sylva reconnaît 20 espèces d'arbres courantes autour de Lyon à partir d'une photo (feuille, écorce,
fleur ou silhouette). Elle propose les 3 espèces les plus probables et alerte si une espèce envahissante
est possible (ailante, robinier faux-acacia, laurier-cerise).

## Résultats (jeu de test)

| Modèle | Top-1 | Top-3 | Envahissantes détectées |
| --- | --- | --- | --- |
| Forêt aléatoire (bloc 3) | 27 % | 47 % | – |
| MobileNetV2 + fine-tuning (bloc 5) | 61 % | 80 % | 92 % (alerte) |

Temps de réponse : 77 ms par photo.

## Les notebooks à lire

| Notebook | Contenu |
| --- | --- |
| `notebooks/bloc3_machine_learning.ipynb` | Cas pratique machine learning : données, descripteurs, 5 familles d'algorithmes, évaluation |
| `notebooks/bloc5_deep_learning.ipynb` | Deep learning et déploiement : CNN, transfer learning, fine-tuning, API |
| `notebooks/01_exploration.ipynb` | Exploration du jeu de données (biais, doublons, licences) |

## Structure

| Dossier | Contenu |
| --- | --- |
| `data/` | `splits.csv` (découpage), `manifest_gbif.csv` (auteur et licence de chaque photo) ; images non versionnées |
| `src/` | Chargement des images, descripteurs, modèles, évaluation, prédiction |
| `scripts/` | Téléchargement GBIF, découpage, entraînements, déploiement |
| `api/` | API FastAPI et page web |
| `tests/` | Tests pytest (données et API) |
| `demo/` | 3 photos du jeu de test pour la démonstration |
| `reports/resultats.csv` | Tableau comparatif de tous les modèles |

## Données

20 espèces, 400 photos par espèce (7 990 après suppression des doublons), observations iNaturalist
validées récupérées via le GBIF, licences CC0 et CC-BY (auteurs crédités dans `data/manifest_gbif.csv`).
Découpage 70 / 15 / 15 par observation, sans fuite.

## Lancer en local (macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/train_transfer.py          # entraînement (≈ 45 min)
uvicorn api.main:app                      # API sur http://127.0.0.1:8000
python -m pytest                          # tests
```

## Déploiement

Image Docker (`Dockerfile`, `requirements-api.txt`) hébergée sur Hugging Face Spaces,
mise en ligne par `scripts/deployer_hf.command`.
