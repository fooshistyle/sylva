#!/bin/zsh
# Prolonge le fine-tuning de MobileNetV2 (≈ 30 min)
cd "$(dirname "$0")/.."
source .venv/bin/activate
python scripts/prolonger_transfer.py 2>&1 | tee models/transfer_prolongation_log.txt
echo "\nTerminé. Tu peux fermer cette fenêtre."
