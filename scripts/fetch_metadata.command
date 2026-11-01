#!/bin/zsh
# Télécharge les métadonnées de Pl@ntNet-300K v2 (sans les 41,8 Go d'images)
cd "$(dirname "$0")/.."
DEST="data/raw/metadata"
BASE="https://zenodo.org/api/records/10419064/files"
mkdir -p "$DEST"
for f in README.md species_metadata.csv plantnet300K_metadata.csv; do
  echo "Téléchargement de $f..."
  curl -fSL --progress-bar "$BASE/$f/content" -o "$DEST/$f" || { echo "Échec pour $f"; exit 1; }
done
ls -lh "$DEST"
echo "\nTerminé. Tu peux fermer cette fenêtre."
