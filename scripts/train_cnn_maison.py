"""Entraîne le CNN maison par tranches d'époques, avec reprise automatique.

Usage : python scripts/train_cnn_maison.py [--tranche 3] [--epoques-max 40]
Relancer la commande reprend là où l'entraînement s'était arrêté, jusqu'à l'arrêt précoce
(pas d'amélioration de la validation pendant PATIENCE époques) ou EPOQUES_MAX.

Sorties dans models/cnn_maison/ : best.keras (meilleure validation), last.keras (reprise),
historique.csv, co2.json ; courbes TensorBoard dans logs/cnn_maison/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from codecarbon import OfflineEmissionsTracker

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import GRAINE, RACINE  # noqa: E402
from src.models import cnn_maison  # noqa: E402

TAILLE, BATCH, PATIENCE = 128, 32, 6
DOSSIER = RACINE / "models" / "cnn_maison"
CACHE = RACINE / "data" / "processed"


def dataset(split, melanger):
    X, y = np.load(CACHE / f"{split}_{TAILLE}_X.npy"), np.load(CACHE / f"{split}_{TAILLE}_y.npy")
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if melanger:
        ds = ds.shuffle(len(X), seed=GRAINE)
    return ds.map(lambda x, e: (tf.cast(x, tf.float32), e)).batch(BATCH).prefetch(tf.data.AUTOTUNE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tranche", type=int, default=3, help="époques par exécution")
    p.add_argument("--epoques-max", type=int, default=40)
    args = p.parse_args()
    keras.utils.set_random_seed(GRAINE)
    DOSSIER.mkdir(parents=True, exist_ok=True)
    fichier_hist, fichier_co2 = DOSSIER / "historique.csv", DOSSIER / "co2.json"

    hist = pd.read_csv(fichier_hist) if fichier_hist.exists() and fichier_hist.stat().st_size else pd.DataFrame()
    deja = len(hist)
    if deja and (deja >= args.epoques_max or deja - 1 - hist["val_accuracy"].idxmax() >= PATIENCE):
        print(f"TERMINÉ : {deja} époques, meilleure val_accuracy {hist['val_accuracy'].max():.3f} "
              f"(époque {hist['val_accuracy'].idxmax() + 1})")
        return

    train, val = dataset("train", True), dataset("val", False)
    if deja:
        modele = keras.models.load_model(DOSSIER / "last.keras")
        print(f"Reprise après {deja} époques")
    else:
        modele = cnn_maison(taille=TAILLE)
        pas = args.epoques_max * len(train)
        modele.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(1e-3, pas)),
                       loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        print(f"Nouveau modèle : {modele.count_params():,} paramètres")

    rappels = [
        keras.callbacks.ModelCheckpoint(DOSSIER / "last.keras"),
        keras.callbacks.CSVLogger(fichier_hist, append=True),
        keras.callbacks.TensorBoard(RACINE / "logs" / "cnn_maison"),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=PATIENCE),
    ]
    meilleur = hist["val_accuracy"].max() if deja else 0.0

    class SauverMeilleur(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            nonlocal meilleur
            if logs["val_accuracy"] > meilleur:
                meilleur = logs["val_accuracy"]
                self.model.save(DOSSIER / "best.keras")

    tracker = OfflineEmissionsTracker(country_iso_code="FRA", log_level="error", save_to_file=False)
    tracker.start(); debut = time.time()
    modele.fit(train, validation_data=val, initial_epoch=deja,
               epochs=min(deja + args.tranche, args.epoques_max),
               callbacks=rappels + [SauverMeilleur()], verbose=2)
    co2 = json.loads(fichier_co2.read_text()) if fichier_co2.exists() else {"kg": 0.0, "secondes": 0.0}
    co2["kg"] += tracker.stop(); co2["secondes"] += time.time() - debut
    fichier_co2.write_text(json.dumps(co2))


if __name__ == "__main__":
    main()
