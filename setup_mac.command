#!/bin/zsh
# Installe l'environnement Python de Sylva sur le Mac
cd "$(dirname "$0")"

# 1. Push sur GitHub avec le token de Fork (macOS demandera d'autoriser l'accès au Trousseau)
if ! git rev-parse --abbrev-ref main@{upstream} >/dev/null 2>&1; then
  export GH_TOKEN=$(security find-generic-password -l "fork:https://github.com.fooshistyle.accesstoken" -w | xxd -r -p | plutil -extract '$objects.3' raw -o - -)
  git -c credential.helper= -c credential.helper='!gh auth git-credential' push -u origin main
  unset GH_TOKEN
fi

# 2. Environnement Python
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
git add requirements.lock.txt && git commit -q -m "Fige les versions des dépendances" && export GH_TOKEN=$(security find-generic-password -l "fork:https://github.com.fooshistyle.accesstoken" -w | xxd -r -p | plutil -extract '$objects.3' raw -o - -) && git -c credential.helper= -c credential.helper='!gh auth git-credential' push && unset GH_TOKEN
echo "\nTerminé. Tu peux fermer cette fenêtre."
