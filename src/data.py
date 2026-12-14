"""Pipeline de chargement des images Sylva.

Une seule source de vérité pour tous les modèles :
- `creer_dataset()` : tf.data.Dataset pour les réseaux de neurones (Keras) ;
- `charger_numpy()` : tableaux NumPy pour les modèles de ML classique (scikit-learn).

Les images sont redimensionnées sans déformation : le petit côté est ramené à la taille
cible, puis l'image est recadrée au centre (format carré attendu par les CNN).
"""
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_IMAGES = RACINE / "data" / "raw" / "gbif"
FICHIER_SPLITS = RACINE / "data" / "splits.csv"

TAILLE_IMAGE = 224
GRAINE = 42
ESPECES_INVASIVES = {"Ailanthus altissima", "Robinia pseudoacacia", "Prunus laurocerasus"}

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


def nom_complet(nom_latin: str) -> str:
    """« Houx (Ilex aquifolium) » : le nom français, puis le nom latin."""
    return f"{NOMS_COMMUNS.get(nom_latin, nom_latin)} ({nom_latin})"


# ---------------------------------------------------------------- métadonnées

def lire_splits() -> pd.DataFrame:
    """Lit data/splits.csv et ajoute le chemin complet de chaque image."""
    df = pd.read_csv(FICHIER_SPLITS)
    df["chemin"] = [str(DOSSIER_IMAGES / d / f) for d, f in zip(df["dossier"], df["fichier"])]
    return df


def noms_classes() -> list[str]:
    """Liste triée des espèces : l'indice dans cette liste est le numéro de classe."""
    return sorted(lire_splits()["espece"].unique())


def _selection(split: str) -> tuple[list[str], np.ndarray]:
    if split not in {"train", "val", "test"}:
        raise ValueError(f"split inconnu : {split!r}")
    df = lire_splits()
    classes = {nom: i for i, nom in enumerate(sorted(df["espece"].unique()))}
    df = df[df["split"] == split]
    return df["chemin"].tolist(), df["espece"].map(classes).to_numpy(dtype=np.int32)


# ---------------------------------------------------------------- images

def charger_image(chemin: tf.Tensor, taille: int = TAILLE_IMAGE) -> tf.Tensor:
    """Lit une image sur le disque, ramène le petit côté à `taille` et recadre au centre."""
    return preparer_image(tf.io.read_file(chemin), taille)


def preparer_image(octets: tf.Tensor, taille: int = TAILLE_IMAGE) -> tf.Tensor:
    """Décode une image (JPEG ou PNG), ramène le petit côté à `taille` et recadre au centre.

    Utilisée à l'entraînement ET par l'API : la photo envoyée par l'utilisateur subit
    exactement le même prétraitement que les photos d'entraînement. Sortie float32 [0, 255].
    """
    image = tf.io.decode_image(octets, channels=3, expand_animations=False)
    hauteur = tf.cast(tf.shape(image)[0], tf.float32)
    largeur = tf.cast(tf.shape(image)[1], tf.float32)
    echelle = taille / tf.minimum(hauteur, largeur)
    nouvelle = tf.cast(tf.math.ceil(tf.stack([hauteur, largeur]) * echelle), tf.int32)
    image = tf.image.resize(image, nouvelle, antialias=True)
    image = tf.image.resize_with_crop_or_pad(image, taille, taille)
    return tf.cast(image, tf.float32)


def couches_augmentation() -> keras.Sequential:
    """Augmentations appliquées uniquement à l'entraînement (photos de terrain très variées)."""
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal", seed=GRAINE),
            keras.layers.RandomRotation(0.05, seed=GRAINE),
            keras.layers.RandomZoom(0.15, seed=GRAINE),
            keras.layers.RandomContrast(0.2, seed=GRAINE),
            keras.layers.RandomBrightness(0.2, value_range=(0, 255), seed=GRAINE),
        ],
        name="augmentation",
    )


# ---------------------------------------------------------------- datasets

def creer_dataset(
    split: str,
    taille: int = TAILLE_IMAGE,
    batch: int = 32,
    augmentation: bool = False,
    normalisation="0-1",
    melanger: bool | None = None,
    cache: bool = False,
) -> tf.data.Dataset:
    """Dataset Keras de (images, étiquettes) pour un split.

    normalisation :
        "0-1"     -> pixels divisés par 255 (CNN entraîné de zéro) ;
        fonction  -> prétraitement d'un modèle pré-entraîné,
                     ex. keras.applications.mobilenet_v2.preprocess_input ;
        None      -> pixels bruts [0, 255].
    melanger : par défaut, seulement pour le split train.
    """
    chemins, etiquettes = _selection(split)
    melanger = (split == "train") if melanger is None else melanger

    ds = tf.data.Dataset.from_tensor_slices((chemins, etiquettes))
    if melanger:
        ds = ds.shuffle(len(chemins), seed=GRAINE, reshuffle_each_iteration=True)
    ds = ds.map(lambda c, e: (charger_image(c, taille), e), num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    ds = ds.batch(batch)
    if augmentation:
        aug = couches_augmentation()
        ds = ds.map(lambda x, e: (aug(x, training=True), e), num_parallel_calls=tf.data.AUTOTUNE)
    if normalisation == "0-1":
        ds = ds.map(lambda x, e: (x / 255.0, e), num_parallel_calls=tf.data.AUTOTUNE)
    elif callable(normalisation):
        ds = ds.map(lambda x, e: (normalisation(x), e), num_parallel_calls=tf.data.AUTOTUNE)
    elif normalisation is not None:
        raise ValueError(f"normalisation inconnue : {normalisation!r}")
    return ds.prefetch(tf.data.AUTOTUNE)


def charger_numpy(split: str, taille: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Images en tableau NumPy uint8 (n, taille, taille, 3) + étiquettes, pour scikit-learn."""
    chemins, etiquettes = _selection(split)
    images = np.stack([charger_image(tf.constant(c), taille).numpy().astype(np.uint8) for c in chemins])
    return images, etiquettes


if __name__ == "__main__":
    classes = noms_classes()
    print(f"{len(classes)} classes : {', '.join(classes[:4])}...")
    for split in ("train", "val", "test"):
        n = len(_selection(split)[0])
        print(f"{split:5s} : {n} images")
    x, y = next(iter(creer_dataset("train", batch=8, augmentation=True)))
    print(f"Batch : images {tuple(x.shape)} {x.dtype}, min {float(tf.reduce_min(x)):.2f}, "
          f"max {float(tf.reduce_max(x)):.2f} ; étiquettes {y.numpy().tolist()}")
