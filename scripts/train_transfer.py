"""Transfer learning : MobileNetV2 pré-entraîné sur ImageNet, adapté aux 20 espèces Sylva.

Deux phases :
1. Extraction de caractéristiques : le réseau pré-entraîné est GELÉ, on n'entraîne que la
   nouvelle tête de classification (quelques milliers de paramètres) avec un pas de 1e-3.
2. Fine-tuning : on DÉGÈLE les dernières couches du réseau et on réentraîne l'ensemble avec
   un pas 100 fois plus petit (1e-5), pour ajuster finement sans détruire ce qui a été appris.

Le modèle sauvegardé prend directement des images 224×224 en pixels bruts [0, 255] :
l'augmentation (active seulement à l'entraînement) et la normalisation sont DANS le modèle,
ce qui simplifie l'API de déploiement.

Usage : python scripts/train_transfer.py
Sorties dans models/transfer/ : best.keras, classes.json, historique.csv, co2.json, metriques.json
"""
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
from src.data import GRAINE, RACINE, couches_augmentation, creer_dataset, noms_classes  # noqa: E402
from src.evaluation import enregistrer, evaluer  # noqa: E402

TAILLE, BATCH = 224, 32
EPOQUES_TETE, EPOQUES_FINE = 12, 15
COUCHES_DEGELEES = 40          # dernières couches de MobileNetV2 réentraînées en phase 2
DOSSIER = RACINE / "models" / "transfer"
NOM = "MobileNetV2 transfer"


def construire(nb_classes: int) -> tuple[keras.Model, keras.Model]:
    base = keras.applications.MobileNetV2(input_shape=(TAILLE, TAILLE, 3), include_top=False,
                                          weights="imagenet")
    base.trainable = False
    entree = keras.Input((TAILLE, TAILLE, 3), name="image")
    x = couches_augmentation()(entree)
    x = keras.layers.Rescaling(1 / 127.5, offset=-1, name="normalisation")(x)  # [-1, 1] comme ImageNet
    x = base(x, training=False)          # BatchNorm toujours en mode inférence
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    sortie = keras.layers.Dense(nb_classes, activation="softmax", name="especes")(x)
    return keras.Model(entree, sortie, name="sylva_mobilenetv2"), base


def entrainer(modele, train, val, epoques, lr, debut, rappels):
    modele.compile(optimizer=keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                   metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(3, name="top3")])
    return modele.fit(train, validation_data=val, initial_epoch=debut, epochs=debut + epoques,
                      callbacks=rappels, verbose=2)


def main():
    keras.utils.set_random_seed(GRAINE)
    DOSSIER.mkdir(parents=True, exist_ok=True)
    classes = noms_classes()
    (DOSSIER / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1))

    train = creer_dataset("train", TAILLE, BATCH, augmentation=False, normalisation=None)
    val = creer_dataset("val", TAILLE, BATCH, normalisation=None)

    modele, base = construire(len(classes))
    print(f"Paramètres : {modele.count_params():,} dont entraînables "
          f"{sum(np.prod(p.shape) for p in modele.trainable_weights):,}")

    def rappels():
        return [
            keras.callbacks.ModelCheckpoint(DOSSIER / "best.keras", monitor="val_accuracy",
                                            save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4,
                                          restore_best_weights=True),
            keras.callbacks.CSVLogger(DOSSIER / "historique.csv", append=True),
            keras.callbacks.TensorBoard(RACINE / "logs" / "transfer"),
        ]

    if (DOSSIER / "historique.csv").exists():
        (DOSSIER / "historique.csv").unlink()

    tracker = OfflineEmissionsTracker(country_iso_code="FRA", log_level="error", save_to_file=False)
    tracker.start(); t0 = time.time()

    print("\n=== Phase 1 : tête seule (réseau gelé) ===")
    h1 = entrainer(modele, train, val, EPOQUES_TETE, 1e-3, 0, rappels())
    fin_phase1 = len(h1.history["loss"])

    print(f"\n=== Phase 2 : fine-tuning des {COUCHES_DEGELEES} dernières couches ===")
    base.trainable = True
    for couche in base.layers[:-COUCHES_DEGELEES]:
        couche.trainable = False
    for couche in base.layers:                       # les BatchNorm restent figées
        if isinstance(couche, keras.layers.BatchNormalization):
            couche.trainable = False
    rappels2 = rappels()
    rappels2[0].best = max(h1.history["val_accuracy"])   # ne pas écraser un meilleur modèle de phase 1
    entrainer(modele, train, val, EPOQUES_FINE, 1e-5, fin_phase1, rappels2)

    kg = tracker.stop(); duree = time.time() - t0
    (DOSSIER / "co2.json").write_text(json.dumps({"kg": kg, "secondes": duree, "fin_phase1": fin_phase1}))

    # ---- évaluation avec le meilleur modèle (même protocole que les autres modèles)
    meilleur = keras.models.load_model(DOSSIER / "best.keras")
    metriques = {}
    for split in ("val", "test"):
        ds = creer_dataset(split, TAILLE, BATCH, normalisation=None)
        y = np.concatenate([e.numpy() for _, e in ds])
        probas = meilleur.predict(ds, verbose=0)
        np.save(DOSSIER / f"probas_{split}.npy", probas); np.save(DOSSIER / f"y_{split}.npy", y)
        res = evaluer(y, probas, classes, NOM, split=split, co2_kg=round(kg, 5),
                      duree_min=round(duree / 60, 1), parametres=meilleur.count_params())
        enregistrer(res); metriques[split] = res
        print(res)

    # ---- temps de réponse pour UNE image (critère client < 2 s)
    image = next(iter(creer_dataset("val", TAILLE, 1, normalisation=None)))[0]
    meilleur.predict(image, verbose=0)
    t = time.time()
    for _ in range(20):
        meilleur(image, training=False)
    metriques["latence_ms"] = round((time.time() - t) / 20 * 1000, 1)
    (DOSSIER / "metriques.json").write_text(json.dumps(metriques, indent=1, ensure_ascii=False))
    print(f"\nLatence : {metriques['latence_ms']} ms par image | CO2 : {kg * 1000:.1f} g | "
          f"durée : {duree / 60:.0f} min")


if __name__ == "__main__":
    main()
