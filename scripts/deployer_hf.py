"""Met en ligne l'application Sylva sur Hugging Face Spaces (Docker).

Prépare un dossier avec seulement ce qui sert en production, puis l'envoie dans un Space.
La connexion à Hugging Face doit être faite avant (hf auth login).
"""
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi

RACINE = Path(__file__).resolve().parent.parent
DOSSIER = RACINE / "deploiement_hf"

FICHIERS = [
    "Dockerfile", "requirements-api.txt",
    "src/__init__.py", "src/data.py", "src/prediction.py",
    "api/main.py", "api/static/index.html",
    "models/transfer/best.keras", "models/transfer/classes.json",
]

FICHE = """---
title: Sylva
emoji: 🌳
colorFrom: green
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Sylva : quel est cet arbre ?

Photographiez un arbre (feuille, écorce, fleur ou silhouette) : Sylva propose les 3 espèces les plus probables
parmi 20 essences courantes autour de Lyon, et alerte si une espèce envahissante est possible
(ailante, robinier faux-acacia, laurier-cerise).

Modèle : MobileNetV2 pré-entraîné sur ImageNet, fine-tuné sur 5 566 photos iNaturalist (GBIF, CC0 / CC-BY).
Projet de certification RNCP38616 (Alyra), Lionel Duport.
"""


def main():
    if DOSSIER.exists():
        shutil.rmtree(DOSSIER)
    for f in FICHIERS:
        cible = DOSSIER / f
        cible.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RACINE / f, cible)
    (DOSSIER / "README.md").write_text(FICHE)

    api = HfApi()
    utilisateur = api.whoami()["name"]
    depot = f"{utilisateur}/sylva"
    api.create_repo(depot, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=DOSSIER, repo_id=depot, repo_type="space",
                      commit_message="Mise en ligne de Sylva")
    print(f"\nEnvoyé. Construction en cours (5 à 10 min) : https://huggingface.co/spaces/{depot}")
    print(f"Adresse de l'application : https://{utilisateur}-sylva.hf.space")


if __name__ == "__main__":
    sys.exit(main())
