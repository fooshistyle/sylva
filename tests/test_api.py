"""Tests de l'API : vérifient qu'une photo connue est bien traitée et que les erreurs sont gérées."""
import pytest

from src.data import RACINE, lire_splits

pytest.importorskip("fastapi")
if not (RACINE / "models" / "transfer" / "best.keras").exists():
    pytest.skip("modèle transfer learning absent", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)


def photo_test(espece: str) -> bytes:
    df = lire_splits()
    chemin = df[(df["split"] == "test") & (df["espece"] == espece)]["chemin"].iloc[0]
    with open(chemin, "rb") as f:
        return f.read()


def test_sante():
    r = client.get("/sante")
    assert r.status_code == 200 and r.json()["statut"] == "ok"


def test_prediction_format():
    r = client.post("/predire", files={"photo": ("arbre.jpg", photo_test("Fagus sylvatica"), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert len(d["propositions"]) == 3
    confiances = [p["confiance"] for p in d["propositions"]]
    assert confiances == sorted(confiances, reverse=True)       # triées de la plus probable à la moins probable
    assert all(0 <= c <= 1 for c in confiances)
    assert d["duree_ms"] < 2000                                   # critère client : moins de 2 secondes


def test_alerte_envahissante_coherente():
    r = client.post("/predire", files={"photo": ("a.jpg", photo_test("Ailanthus altissima"), "image/jpeg")})
    d = r.json()
    assert d["alerte_envahissante"] == any(p["envahissante"] for p in d["propositions"])


def test_fichier_pas_une_image():
    r = client.post("/predire", files={"photo": ("texte.txt", b"ceci n'est pas une image", "text/plain")})
    assert r.status_code == 400


def test_fichier_vide():
    r = client.post("/predire", files={"photo": ("vide.jpg", b"", "image/jpeg")})
    assert r.status_code == 400
