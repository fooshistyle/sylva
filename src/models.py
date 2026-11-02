"""Architectures des modèles Sylva."""
import keras
from keras import layers

from src.data import couches_augmentation


def cnn_maison(nb_classes: int = 20, taille: int = 128, filtres=(32, 64, 128, 256), dropout: float = 0.4):
    """CNN entraîné de zéro : 4 blocs convolutifs + tête de classification.

    Chaque bloc : convolution 3×3 -> normalisation de batch -> ReLU -> max pooling (taille ÷ 2).
    La profondeur (nombre de filtres) double à chaque bloc pendant que l'image rétrécit :
    on passe de motifs simples (bords, couleurs) à des motifs complexes (nervures, écorces).
    Global Average Pooling plutôt que Flatten : beaucoup moins de paramètres, donc moins de surapprentissage.
    L'augmentation et la mise à l'échelle [0, 1] font partie du modèle : il reçoit des pixels bruts
    (0-255), à l'entraînement comme en production, et l'augmentation n'est active qu'à l'entraînement.
    """
    entree = keras.Input((taille, taille, 3), name="image")
    x = couches_augmentation()(entree)
    x = layers.Rescaling(1 / 255, name="mise_a_echelle")(x)
    for i, f in enumerate(filtres, start=1):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"bloc{i}_conv")(x)
        x = layers.BatchNormalization(name=f"bloc{i}_bn")(x)
        x = layers.ReLU(name=f"bloc{i}_relu")(x)
        x = layers.MaxPooling2D(name=f"bloc{i}_pool")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    sortie = layers.Dense(nb_classes, activation="softmax", name="especes")(x)
    return keras.Model(entree, sortie, name="cnn_maison")
