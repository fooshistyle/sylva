#!/bin/zsh
# Lance l'API Sylva en local, puis ouvre la page dans le navigateur
cd "$(dirname "$0")/.."
source .venv/bin/activate
(sleep 6 && open http://127.0.0.1:8000/) &
uvicorn api.main:app --port 8000
