#!/bin/zsh
# Télécharge le dataset Sylva : 400 photos par espèce depuis GBIF (iNaturalist, observations vérifiées,
# licences CC0 / CC-BY, Europe). Relançable sans risque : les photos déjà présentes sont sautées.
cd "$(dirname "$0")/.."
export N_PAR_ESPECE=400 MAX_PAR_OBS=3
mkdir -p data/raw/gbif
python3 - <<'PY'
import json, subprocess, csv, os, urllib.parse
ESPECES = ["Robinia pseudoacacia","Fraxinus excelsior","Acer platanoides","Acer pseudoplatanus","Acer campestre",
 "Carpinus betulus","Prunus avium","Quercus robur","Ailanthus altissima","Fagus sylvatica","Aesculus hippocastanum",
 "Ilex aquifolium","Juglans regia","Populus nigra","Ulmus minor","Quercus pubescens","Crataegus monogyna",
 "Corylus avellana","Sambucus nigra","Prunus laurocerasus"]
INAT = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
N, MAXOBS = int(os.environ["N_PAR_ESPECE"]), int(os.environ["MAX_PAR_OBS"])
def get(url):
    return json.loads(subprocess.run(["curl", "-s", url], capture_output=True, text=True).stdout)
rows = []
for nom in ESPECES:
    key = get("https://api.gbif.org/v1/species/match?strict=true&name=" + urllib.parse.quote(nom)).get("usageKey")
    slug = nom.lower().replace(" ", "_")
    n, offset = 0, 0
    while n < N:
        url = (f"https://api.gbif.org/v1/occurrence/search?taxonKey={key}&mediaType=StillImage&datasetKey={INAT}"
               f"&continent=EUROPE&license=CC0_1_0&license=CC_BY_4_0&limit=300&offset={offset}")
        page = get(url)
        for occ in page.get("results", []):
            imgs = [m for m in occ.get("media", []) if m.get("type") == "StillImage" and m.get("identifier")]
            for i, m in enumerate(imgs[:MAXOBS]):
                if n >= N: break
                src = m["identifier"].replace("/original.", "/medium.")
                rows.append({"espece": nom, "dossier": slug, "fichier": f"{occ['key']}_{i}.jpg", "gbif_id": occ["key"],
                    "observation": occ.get("occurrenceID", ""), "pays": occ.get("countryCode", ""),
                    "date": occ.get("eventDate", ""), "mois": occ.get("month", ""),
                    "licence": occ.get("license", ""), "auteur": m.get("rightsHolder") or occ.get("recordedBy", ""), "url": src})
                n += 1
        offset += 300
        if page.get("endOfRecords", True): break
    print(f"{nom:28s} {n:4d} photos" + ("   <-- MOINS DE " + str(N) if n < N else ""))
with open("data/manifest_gbif.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open("data/raw/gbif/_a_telecharger.txt", "w") as f:
    for r in rows:
        dest = f"data/raw/gbif/{r['dossier']}/{r['fichier']}"
        if not os.path.exists(dest): f.write(f"{r['url']}\t{dest}\n")
print(f"\nManifeste : {len(rows)} photos -> data/manifest_gbif.csv")
PY
echo "\nTéléchargement des images (8 en parallèle)..."
TOTAL=$(wc -l < data/raw/gbif/_a_telecharger.txt | tr -d ' ')
echo "$TOTAL images à télécharger"
cat data/raw/gbif/_a_telecharger.txt | xargs -P 8 -L 1 sh -c 'mkdir -p "$(dirname "$1")" && curl -sfL --retry 2 "$0" -o "$1" || echo "échec : $0"'
rm -f data/raw/gbif/_a_telecharger.txt
echo "\nPhotos par espèce :"
for d in data/raw/gbif/*/; do printf "%-28s %s\n" "$(basename $d)" "$(ls $d | wc -l | tr -d ' ')"; done
du -sh data/raw/gbif
echo "\nTerminé. Tu peux fermer cette fenêtre."
