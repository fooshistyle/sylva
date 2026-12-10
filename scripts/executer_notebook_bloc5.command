#!/bin/zsh
# Exécute le notebook du bloc 5 (après train_transfer.command) et enregistre les résultats dedans
cd "$(dirname "$0")/.."
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 \
  notebooks/bloc5_deep_learning.ipynb
echo "\nTerminé. Tu peux fermer cette fenêtre."
