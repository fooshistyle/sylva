#!/bin/zsh
# Exécute le notebook du bloc 3 et enregistre les résultats dedans (≈ 5 min)
cd "$(dirname "$0")/.."
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 \
  notebooks/bloc3_machine_learning.ipynb
echo "\nTerminé. Tu peux fermer cette fenêtre."
