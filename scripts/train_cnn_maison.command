#!/bin/zsh
# Entraîne le CNN maison sur le Mac (reprise automatique si interrompu)
cd "$(dirname "$0")/.."
source .venv/bin/activate
python scripts/train_cnn_maison.py --tranche 40 --epoques-max 40
python scripts/train_cnn_maison.py
echo "\nTerminé. Tu peux fermer cette fenêtre."
