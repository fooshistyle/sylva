# Sylva

*Photographiez un arbre, découvrez son espèce.*

Projet de certification Alyra (RNCP38616 BC03 et BC05), soutenance du 15 au 17 décembre 2026.

Sylva est une app qui identifie l'espèce d'un arbre à partir d'une photo, avec une comparaison
ML classique vs deep learning, en précision et en CO2 émis (CodeCarbon).

## Structure

| Dossier | Contenu |
| --- | --- |
| `data/raw` | Images Pl@ntNet-300K filtrées (non versionnées) |
| `data/processed` | Données prêtes pour l'entraînement (non versionnées) |
| `data/test_lyon` | Photos prises à Lyon, jeu de test « vraie vie » |
| `notebooks` | Exploration, baselines, entraînements |
| `src` | Code réutilisable (chargement, modèles, évaluation) |
| `models` | Modèles exportés (non versionnés) |
| `logs` | Logs TensorBoard |
| `api` | API FastAPI de prédiction |
| `tests` | Tests pytest |
| `scripts` | Utilitaires (`check_env.py`) |

## Installation (macOS)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_env.py
```

## Suivi des entraînements

```bash
tensorboard --logdir logs
```

## Dataset

Pl@ntNet-300K v2 : https://zenodo.org/records/4726653/latest
