#!/bin/zsh
# Liste les espèces de plantes observées sur GBIF autour de la forêt de Vancia (rayon 3 km)
cd "$(dirname "$0")/.."
OUT="data/raw/metadata/especes_vancia.json"
echo "Localisation de Vancia..."
COORD=$(curl -s -A "sylva-projet-alyra" "https://nominatim.openstreetmap.org/search?q=For%C3%AAt+de+Vancia&format=json&limit=1" \
  | python3 -c "import json,sys;d=json.load(sys.stdin);print(f\"{d[0]['lat']},{d[0]['lon']}\" if d else '')")
[ -z "$COORD" ] && COORD=$(curl -s -A "sylva-projet-alyra" "https://nominatim.openstreetmap.org/search?q=Vancia,+Rillieux-la-Pape&format=json&limit=1" \
  | python3 -c "import json,sys;d=json.load(sys.stdin);print(f\"{d[0]['lat']},{d[0]['lon']}\" if d else '45.835,4.905')")
echo "Centre : $COORD (rayon 3 km)"
curl -s "https://api.gbif.org/v1/occurrence/search?geoDistance=$COORD,3km&kingdomKey=6&limit=0&facet=speciesKey&facetLimit=400" -o "$OUT.tmp"
python3 - "$OUT.tmp" "$OUT" "$COORD" <<'PY'
import json, sys, subprocess
d = json.load(open(sys.argv[1]))
res = {"centre": sys.argv[3], "total": d["count"], "especes": []}
for f in d["facets"][0]["counts"] if d.get("facets") else []:
    k = f["name"]
    sp = json.loads(subprocess.run(["curl", "-s", f"https://api.gbif.org/v1/species/{k}"], capture_output=True, text=True).stdout or "{}")
    res["especes"].append({"key": k, "nom": sp.get("species") or sp.get("scientificName"), "genre": sp.get("genus"), "famille": sp.get("family"), "obs": f["count"]})
json.dump(res, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print(f"{len(res['especes'])} espèces de plantes, {res['total']} observations.")
PY
rm -f "$OUT.tmp"
echo "\nTerminé. Tu peux fermer cette fenêtre."
