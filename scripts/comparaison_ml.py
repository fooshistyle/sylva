"""Épreuve 1 (bloc 03) : comparaison de 5 familles d'algorithmes de ML classique.

Mêmes descripteurs pour tous (histogramme HSV + HOG, 1892 valeurs par image, cf. src/features.py),
hyperparamètres choisis sur la validation, puis évaluation finale du modèle retenu sur le test.

Usage : python scripts/comparaison_ml.py lr knn svm rf gb test
"""
import sys
import time
from pathlib import Path

import numpy as np
from codecarbon import OfflineEmissionsTracker
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, evaluation, features  # noqa: E402

G = data.GRAINE
CACHE = data.RACINE / "data" / "processed"


def acp(modele):
    """Standardisation puis ACP (95 % de la variance) : indispensable aux modèles à distance."""
    return make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=G), modele)


MODELES = {
    "lr": ("Régression logistique", lambda: acp(LogisticRegression(C=0.01, max_iter=2000))),
    "knn": ("KNN (k=15)", lambda: acp(KNeighborsClassifier(15, weights="distance"))),
    "svm": ("SVM RBF", lambda: acp(SVC(C=1, kernel="rbf", random_state=G))),
    "rf": ("Forêt aléatoire", lambda: RandomForestClassifier(500, max_features="sqrt", n_jobs=-1,
                                                             random_state=G)),
    "gb": ("Gradient boosting", lambda: HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, early_stopping=True, random_state=G)),
}


def scores(modele, X):
    return modele.predict_proba(X) if hasattr(modele, "predict_proba") else modele.decision_function(X)


def entrainer(cle, Xt, yt, Xv, yv, classes, split="val"):
    nom, fabrique = MODELES[cle]
    modele = fabrique()
    tracker = OfflineEmissionsTracker(country_iso_code="FRA", log_level="error", save_to_file=False)
    tracker.start(); t = time.time()
    modele.fit(Xt, yt)
    duree, co2 = time.time() - t, tracker.stop() * 1000
    r = evaluation.evaluer(yv, scores(modele, Xv), classes, nom, split=split,
                           duree_s=round(duree, 1), co2_g=round(co2, 3))
    evaluation.enregistrer(r)
    print(r)
    return modele


def main(cles):
    classes = data.noms_classes()
    d = np.load(CACHE / "features_128.npz")
    Xt, yt, Xv, yv = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    for cle in cles:
        if cle in MODELES:
            entrainer(cle, Xt, yt, Xv, yv, classes)
    if "test" in cles:   # modèle retenu : forêt aléatoire, évalué une seule fois sur le test
        fichier = CACHE / "features_128_test.npz"
        if not fichier.exists():
            X = features.extraire(np.load(CACHE / "test_128_X.npy"))
            np.savez_compressed(fichier, X_test=X, y_test=np.load(CACHE / "test_128_y.npy"))
        dt = np.load(fichier)
        entrainer("rf", Xt, yt, dt["X_test"], dt["y_test"], classes, split="test")


if __name__ == "__main__":
    main(sys.argv[1:] or ["lr", "knn", "svm", "rf", "gb", "test"])
