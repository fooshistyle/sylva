#!/bin/zsh
# Met en ligne Sylva sur Hugging Face Spaces
cd "$(dirname "$0")/.."
source .venv/bin/activate
pip install -q "huggingface_hub>=1.0"
echo "\n--- Connexion à Hugging Face ---"
echo "Colle ton jeton (token) Hugging Face quand il est demandé (il ne s'affiche pas, c'est normal)."
hf auth whoami >/dev/null 2>&1 || hf auth login
python scripts/deployer_hf.py
echo "\nTerminé. Tu peux fermer cette fenêtre."
