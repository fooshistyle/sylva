"""Découpe le dataset GBIF en train / val / test PAR OBSERVATION.

Toutes les photos d'une même observation (même arbre, même jour) vont dans le même split,
pour éviter qu'une photo du test ressemble presque à l'identique à une photo d'entraînement.
Les fichiers strictement identiques (même photo publiée dans deux observations) sont
retirés avant le découpage : on n'en garde qu'un exemplaire.
Le découpage est stratifié par espèce et reproductible (graine fixe).

Usage : python scripts/make_splits.py
Sortie : data/splits.csv (une ligne par photo, colonne `split`)
"""
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

GRAINE = 42
PROPORTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
RACINE = Path(__file__).resolve().parent.parent
MANIFESTE = RACINE / "data" / "manifest_gbif.csv"
SORTIE = RACINE / "data" / "splits.csv"


def main():
    lignes = list(csv.DictReader(MANIFESTE.open(encoding="utf-8")))

    # retrait des doublons exacts (comparaison du contenu des fichiers)
    vus, uniques = set(), []
    for ligne in lignes:
        chemin = RACINE / "data" / "raw" / "gbif" / ligne["dossier"] / ligne["fichier"]
        empreinte = hashlib.md5(chemin.read_bytes()).hexdigest()
        if empreinte not in vus:
            vus.add(empreinte)
            uniques.append(ligne)
    print(f"Doublons exacts retirés : {len(lignes) - len(uniques)}")
    lignes = uniques

    # photos regroupées par espèce puis par observation
    obs_par_espece = defaultdict(lambda: defaultdict(list))
    for ligne in lignes:
        obs_par_espece[ligne["espece"]][ligne["gbif_id"]].append(ligne)

    rng = random.Random(GRAINE)
    for espece in sorted(obs_par_espece):
        observations = sorted(obs_par_espece[espece])
        rng.shuffle(observations)
        total = sum(len(obs_par_espece[espece][o]) for o in observations)
        cibles = {"val": PROPORTIONS["val"] * total, "test": PROPORTIONS["test"] * total}
        remplis = Counter()
        for obs in observations:
            photos = obs_par_espece[espece][obs]
            # remplit val puis test jusqu'à leur cible, le reste va en train
            split = next((s for s in ("val", "test") if remplis[s] + len(photos) <= cibles[s] + 1), "train")
            remplis[split] += len(photos)
            for photo in photos:
                photo["split"] = split

    champs = ["espece", "dossier", "fichier", "gbif_id", "split", "pays", "mois", "licence", "auteur"]
    with SORTIE.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=champs, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(lignes, key=lambda l: (l["espece"], l["split"], l["fichier"])))

    # contrôles
    splits_par_obs = defaultdict(set)
    for l in lignes:
        splits_par_obs[l["gbif_id"]].add(l["split"])
    fuites = sum(1 for s in splits_par_obs.values() if len(s) > 1)
    print(f"{'espèce':26s} {'train':>6s} {'val':>5s} {'test':>5s}")
    par_espece = defaultdict(Counter)
    for l in lignes:
        par_espece[l["espece"]][l["split"]] += 1
    for e in sorted(par_espece):
        c = par_espece[e]
        print(f"{e:26s} {c['train']:6d} {c['val']:5d} {c['test']:5d}")
    tot = Counter(l["split"] for l in lignes)
    print(f"{'TOTAL':26s} {tot['train']:6d} {tot['val']:5d} {tot['test']:5d}")
    print(f"\nObservations présentes dans plusieurs splits : {fuites}")
    print(f"Fichier écrit : {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
