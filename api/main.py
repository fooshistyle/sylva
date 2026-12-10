"""API Sylva : reconnaissance d'arbres par photo.

Lancer en local :  uvicorn api.main:app --reload
- page web  : http://127.0.0.1:8000/
- doc API   : http://127.0.0.1:8000/docs
"""
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from src.data import RACINE
from src.prediction import Predicteur

TAILLE_MAX = 10 * 1024 * 1024          # 10 Mo
JOURNAL = RACINE / "logs" / "predictions.csv"

app = FastAPI(title="Sylva", description="Reconnaissance d'arbres par photo et alerte espèces envahissantes",
              version="1.0")
predicteur = Predicteur()               # chargé une seule fois au démarrage


def journaliser(resultat: dict, duree_ms: float):
    """Monitoring : chaque prédiction est enregistrée (date, espèce, confiance, durée)."""
    JOURNAL.parent.mkdir(exist_ok=True)
    nouveau = not JOURNAL.exists()
    with JOURNAL.open("a", newline="") as f:
        w = csv.writer(f)
        if nouveau:
            w.writerow(["date", "espece", "confiance", "sur", "alerte", "duree_ms", "version_modele"])
        p = resultat["propositions"][0]
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), p["espece"], p["confiance"],
                    resultat["sur"], resultat["alerte_envahissante"], round(duree_ms), resultat["version_modele"]])


@app.get("/", include_in_schema=False)
def accueil():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/sante")
def sante():
    """Vérifie que le service et le modèle sont en ligne."""
    return {"statut": "ok", "version_modele": predicteur.version}


@app.post("/predire")
async def predire(photo: UploadFile = File(...)):
    """Reçoit une photo d'arbre, renvoie les 3 espèces les plus probables et l'alerte envahissante."""
    octets = await photo.read()
    if not octets:
        raise HTTPException(400, "Fichier vide")
    if len(octets) > TAILLE_MAX:
        raise HTTPException(413, "Photo trop lourde (10 Mo maximum)")
    debut = time.perf_counter()
    try:
        resultat = predicteur.predire(octets)
    except Exception:
        raise HTTPException(400, "Le fichier n'est pas une image lisible (JPEG ou PNG)")
    duree_ms = (time.perf_counter() - debut) * 1000
    resultat["duree_ms"] = round(duree_ms)
    try:
        journaliser(resultat, duree_ms)
    except OSError:
        pass                            # le monitoring ne doit jamais empêcher de répondre à l'utilisateur
    return resultat


@app.get("/statistiques")
def statistiques():
    """Résumé du journal des prédictions (monitoring)."""
    if not JOURNAL.exists():
        return {"predictions": 0}
    with JOURNAL.open() as f:
        lignes = list(csv.DictReader(f))
    confiances = [float(l["confiance"]) for l in lignes]
    return {
        "predictions": len(lignes),
        "confiance_moyenne": round(sum(confiances) / len(confiances), 3),
        "part_incertaines": round(sum(l["sur"] == "False" for l in lignes) / len(lignes), 3),
        "alertes_envahissantes": sum(l["alerte"] == "True" for l in lignes),
        "duree_moyenne_ms": round(sum(float(l["duree_ms"]) for l in lignes) / len(lignes)),
    }
