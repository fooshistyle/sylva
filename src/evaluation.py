"""Évaluation commune à tous les modèles Sylva.

Chaque modèle produit une matrice de probabilités (n_images × 20 classes) ;
les mêmes métriques sont calculées pour tous, ce qui rend la comparaison honnête.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score, recall_score, top_k_accuracy_score

from src.data import ESPECES_INVASIVES, RACINE, nom_complet

FICHIER_RESULTATS = RACINE / "reports" / "resultats.csv"


def evaluer(y_vrai, probas, classes, modele, split="val", **infos) -> dict:
    """Calcule les métriques de référence du projet (cf. docs/besoin_client.md)."""
    y_pred = probas.argmax(axis=1)
    etiquettes = np.arange(len(classes))
    idx_invasives = [i for i, c in enumerate(classes) if c in ESPECES_INVASIVES]
    rappels = recall_score(y_vrai, y_pred, labels=etiquettes, average=None, zero_division=0)
    return {
        "modele": modele,
        "split": split,
        "top1": round(float((y_pred == y_vrai).mean()), 4),
        "top3": round(float(top_k_accuracy_score(y_vrai, probas, k=3, labels=etiquettes)), 4),
        "f1_macro": round(float(f1_score(y_vrai, y_pred, average="macro")), 4),
        "rappel_invasives": round(float(rappels[idx_invasives].mean()), 4),
        **infos,
    }


def enregistrer(resultat: dict) -> pd.DataFrame:
    """Ajoute (ou remplace) la ligne du modèle dans reports/resultats.csv et renvoie le tableau."""
    FICHIER_RESULTATS.parent.mkdir(exist_ok=True)
    df = pd.read_csv(FICHIER_RESULTATS) if FICHIER_RESULTATS.exists() else pd.DataFrame()
    if not df.empty:
        df = df[~((df["modele"] == resultat["modele"]) & (df["split"] == resultat["split"]))]
    df = pd.concat([df, pd.DataFrame([resultat])], ignore_index=True)
    df.to_csv(FICHIER_RESULTATS, index=False)
    return df


def tracer_confusion(y_vrai, y_pred, classes, titre, fichier: Path | None = None):
    """Matrice de confusion normalisée par ligne (rappel par espèce)."""
    mat = confusion_matrix(y_vrai, y_pred, labels=np.arange(len(classes)), normalize="true")
    noms = [nom_complet(c) for c in classes]   # « Houx (Ilex aquifolium) »
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(mat, cmap="Greens", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
                xticklabels=noms, yticklabels=noms, cbar=False, ax=ax)
    ax.set_xlabel("Espèce prédite"); ax.set_ylabel("Espèce réelle"); ax.set_title(titre)
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    plt.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=90)
    return fig


def confusions_principales(y_vrai, y_pred, classes, n=8) -> pd.DataFrame:
    """Les paires (réelle -> prédite) les plus fréquentes parmi les erreurs."""
    erreurs = pd.DataFrame({"reelle": np.array(classes)[y_vrai], "predite": np.array(classes)[y_pred]})
    erreurs = erreurs[erreurs["reelle"] != erreurs["predite"]]
    return erreurs.value_counts().head(n).rename("nombre").reset_index()
