#!/bin/zsh
# Compte les photos disponibles sur GBIF (iNaturalist, observations vérifiées) pour des arbres courants
cd "$(dirname "$0")/.."
OUT="data/raw/metadata/gbif_counts.csv"
INAT="50c9509d-22c7-4a22-a47d-8c48425ef4a7"
echo "espece,taxon_key,photos_france,photos_france_libres,photos_europe_libres" > "$OUT"
while IFS= read -r name; do
  [ -z "$name" ] && continue
  q=${name// /%20}
  key=$(curl -s "https://api.gbif.org/v1/species/match?name=$q" | python3 -c "import json,sys;print(json.load(sys.stdin).get('usageKey',''))")
  base="https://api.gbif.org/v1/occurrence/search?taxonKey=$key&mediaType=StillImage&datasetKey=$INAT&limit=0"
  fr=$(curl -s "$base&country=FR" | python3 -c "import json,sys;print(json.load(sys.stdin)['count'])")
  frl=$(curl -s "$base&country=FR&license=CC0_1_0&license=CC_BY_4_0" | python3 -c "import json,sys;print(json.load(sys.stdin)['count'])")
  eul=$(curl -s "$base&continent=EUROPE&license=CC0_1_0&license=CC_BY_4_0" | python3 -c "import json,sys;print(json.load(sys.stdin)['count'])")
  echo "$name,$key,$fr,$frl,$eul" | tee -a "$OUT"
done <<'LIST'
Platanus x hispanica
Quercus robur
Quercus pubescens
Quercus ilex
Quercus rubra
Fagus sylvatica
Carpinus betulus
Betula pendula
Acer pseudoplatanus
Acer platanoides
Acer campestre
Fraxinus excelsior
Tilia cordata
Tilia platyphyllos
Aesculus hippocastanum
Castanea sativa
Robinia pseudoacacia
Ailanthus altissima
Celtis australis
Populus nigra
Salix alba
Alnus glutinosa
Juglans regia
Prunus avium
Ginkgo biloba
Liriodendron tulipifera
Magnolia grandiflora
Ulmus minor
Sorbus aucuparia
Paulownia tomentosa
Pinus sylvestris
Pinus nigra
Pinus pinea
Cedrus atlantica
Cedrus libani
Picea abies
Abies alba
Larix decidua
Taxus baccata
Ilex aquifolium
LIST
echo "\nRésultats dans $OUT. Tu peux fermer cette fenêtre."
