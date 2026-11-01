#!/bin/zsh
# Installe l'environnement Python de Sylva sur le Mac
cd "$(dirname "$0")"
PY=""
for v in python3.12 python3.11; do command -v $v >/dev/null && PY=$v && break; done
if [ -z "$PY" ]; then
  echo "Python 3.12 absent : installation via Homebrew..."
  brew install python@3.12 && PY=python3.12
fi
echo "Utilisation de $PY"
$PY -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_env.py
pip freeze > requirements.lock.txt
echo "\nTerminé. Tu peux fermer cette fenêtre."
