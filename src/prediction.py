"""Prédiction Sylva : une photo -> les 3 espèces les plus probables + alerte espèce envahissante."""
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from src.data import ESPECES_INVASIVES, RACINE, TAILLE_IMAGE, preparer_image

DOSSIER_MODELE = RACINE / "models" / "transfer"
SEUIL_CONFIANCE = 0.40   # en dessous, Sylva préfère dire « je ne suis pas sûr »

NOMS_COMMUNS = {
    "Acer campestre": "Érable champêtre", "Acer platanoides": "Érable plane",
    "Acer pseudoplatanus": "Érable sycomore", "Aesculus hippocastanum": "Marronnier d'Inde",
    "Ailanthus altissima": "Ailante glanduleux", "Carpinus betulus": "Charme",
    "Corylus avellana": "Noisetier", "Crataegus monogyna": "Aubépine",
    "Fagus sylvatica": "Hêtre", "Fraxinus excelsior": "Frêne élevé",
    "Ilex aquifolium": "Houx", "Juglans regia": "Noyer", "Populus nigra": "Peuplier noir",
    "Prunus avium": "Merisier", "Prunus laurocerasus": "Laurier-cerise",
    "Quercus pubescens": "Chêne pubescent", "Quercus robur": "Chêne pédonculé",
    "Robinia pseudoacacia": "Robinier faux-acacia", "Sambucus nigra": "Sureau noir",
    "Ulmus minor": "Orme champêtre",
}


class Predicteur:
    """Charge le modèle une seule fois, puis prédit photo après photo."""

    def __init__(self, dossier: Path = DOSSIER_MODELE):
        self.modele = keras.models.load_model(dossier / "best.keras")
        self.classes = json.loads((dossier / "classes.json").read_text())
        self.version = f"mobilenetv2-{int((dossier / 'best.keras').stat().st_mtime)}"
        # préchauffage : la toute première prédiction est lente, on la fait au démarrage
        self.modele(tf.zeros((1, TAILLE_IMAGE, TAILLE_IMAGE, 3)), training=False)

    def predire(self, octets: bytes) -> dict:
        image = preparer_image(tf.constant(octets), TAILLE_IMAGE)
        probas = self.modele(image[tf.newaxis], training=False).numpy()[0]
        top3 = np.argsort(probas)[::-1][:3]
        propositions = [
            {
                "espece": self.classes[i],
                "nom_commun": NOMS_COMMUNS.get(self.classes[i], self.classes[i]),
                "confiance": round(float(probas[i]), 3),
                "envahissante": self.classes[i] in ESPECES_INVASIVES,
            }
            for i in top3
        ]
        meilleure = propositions[0]
        return {
            "propositions": propositions,
            "sur": meilleure["confiance"] >= SEUIL_CONFIANCE,
            # alerte si une envahissante figure parmi les 3 propositions (on préfère une fausse alerte à un oubli)
            "alerte_envahissante": any(p["envahissante"] for p in propositions),
            "version_modele": self.version,
        }
