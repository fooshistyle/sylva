"""Extraction de caractéristiques « à la main » pour les modèles de ML classique.

Un SVM ou une forêt aléatoire ne savent pas lire des pixels bruts efficacement :
on résume chaque image par deux familles de descripteurs.
- Couleur : histogramme 3D dans l'espace HSV (teinte, saturation, valeur), 8×4×4 cases,
  robuste aux variations de luminosité.
- Forme et texture : HOG (histogrammes de gradients orientés), qui capture les contours
  (nervures, bords des feuilles, motifs d'écorce).
"""
import numpy as np
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

CASES_HSV = (8, 4, 4)


def histogramme_couleur(image: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(image).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=CASES_HSV, range=((0, 1), (0, 1), (0, 1)))
    hist = hist.ravel()
    return hist / hist.sum()


def descripteur_hog(image: np.ndarray) -> np.ndarray:
    return hog(rgb2gray(image), orientations=9, pixels_per_cell=(16, 16),
               cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)


def extraire(images: np.ndarray) -> np.ndarray:
    """(n, h, w, 3) uint8 -> (n, d) : couleur + HOG concaténés."""
    return np.stack([np.concatenate([histogramme_couleur(im), descripteur_hog(im)]) for im in images])
