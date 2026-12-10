"""Prolonge le fine-tuning de MobileNetV2 là où il s'était arrêté.

Pourquoi : au premier entraînement, la meilleure validation était à la toute dernière époque
(le modèle progressait encore). On reprend donc le meilleur modèle et on continue le fine-tuning
avec le même petit pas d'apprentissage (1e-5), jusqu'à ce que la validation ne progresse plus.

Usage : python scripts/prolonger_transfer.py
"""
import json
import shutil
import sys
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from codecarbon import OfflineEmissionsTracker

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import GRAINE, RACINE, creer_dataset, noms_classes  # noqa: E402
from src.evaluation import enregistrer, evaluer  # noqa: E402

TAILLE, BATCH, EPOQUES_EN_PLUS, COUCHES_DEGELEES = 224, 32, 15, 40
DOSSIER = RACINE / "models" / "transfer"
NOM = "MobileNetV2 transfer"


def main():
    keras.utils.set_random_seed(GRAINE)
    classes = noms_classes()
    historique = pd.read_csv(DOSSIER / "historique.csv")
    deja = len(historique)
    meilleur_avant = historique["val_accuracy"].max()

    shutil.copy(DOSSIER / "best.keras", DOSSIER / "best_avant_prolongation.keras")   # sauvegarde de sécurité
    modele = keras.models.load_model(DOSSIER / "best.keras")

    # même configuration qu'en phase 2 : 40 dernières couches dégelées, BatchNorm figées
    base = next(c for c in modele.layers if isinstance(c, keras.Model))
    base.trainable = True
    for couche in base.layers[:-COUCHES_DEGELEES]:
        couche.trainable = False
    for couche in base.layers:
        if isinstance(couche, keras.layers.BatchNormalization):
            couche.trainable = False
    print(f"Reprise après {deja} époques (meilleure val_accuracy {meilleur_avant:.3f}), "
          f"{sum(np.prod(p.shape) for p in modele.trainable_weights):,} paramètres entraînables")

    modele.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy",
                   metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(3, name="top3")])
    sauvegarde = keras.callbacks.ModelCheckpoint(DOSSIER / "best.keras", monitor="val_accuracy", save_best_only=True)
    sauvegarde.best = meilleur_avant          # n'écrase le modèle que s'il fait mieux
    rappels = [
        sauvegarde,
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        keras.callbacks.CSVLogger(DOSSIER / "historique.csv", append=True),
        keras.callbacks.TensorBoard(RACINE / "logs" / "transfer"),
    ]

    train = creer_dataset("train", TAILLE, BATCH, normalisation=None)
    val = creer_dataset("val", TAILLE, BATCH, normalisation=None)
    tracker = OfflineEmissionsTracker(country_iso_code="FRA", log_level="error", save_to_file=False)
    tracker.start(); t0 = time.time()
    modele.fit(train, validation_data=val, initial_epoch=deja, epochs=deja + EPOQUES_EN_PLUS,
               callbacks=rappels, verbose=2)
    kg, duree = tracker.stop(), time.time() - t0

    co2 = json.loads((DOSSIER / "co2.json").read_text())
    co2["kg"] += kg; co2["secondes"] += duree; co2["fin_premier_entrainement"] = deja
    (DOSSIER / "co2.json").write_text(json.dumps(co2))

    # ---- même évaluation qu'avant, avec le meilleur modèle
    meilleur = keras.models.load_model(DOSSIER / "best.keras")
    metriques = {}
    for split in ("val", "test"):
        ds = creer_dataset(split, TAILLE, BATCH, normalisation=None)
        y = np.concatenate([e.numpy() for _, e in ds])
        probas = meilleur.predict(ds, verbose=0)
        np.save(DOSSIER / f"probas_{split}.npy", probas); np.save(DOSSIER / f"y_{split}.npy", y)
        res = evaluer(y, probas, classes, NOM, split=split, co2_kg=round(co2["kg"], 5),
                      duree_min=round(co2["secondes"] / 60, 1), parametres=meilleur.count_params())
        enregistrer(res); metriques[split] = res
        print(res)
    image = next(iter(creer_dataset("val", TAILLE, 1, normalisation=None)))[0]
    meilleur.predict(image, verbose=0)
    t = time.time()
    for _ in range(20):
        meilleur(image, training=False)
    metriques["latence_ms"] = round((time.time() - t) / 20 * 1000, 1)
    (DOSSIER / "metriques.json").write_text(json.dumps(metriques, indent=1, ensure_ascii=False))
    print(f"\nAvant : val top-1 {meilleur_avant:.3f} | Après : val top-1 {metriques['val']['top1']:.3f}, "
          f"top-3 {metriques['val']['top3']:.3f} | test top-3 {metriques['test']['top3']:.3f}")


if __name__ == "__main__":
    main()
