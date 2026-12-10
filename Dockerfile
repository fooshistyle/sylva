# Image de production de l'API Sylva
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Seulement ce qui sert à prédire : le code et le modèle final
COPY src/__init__.py src/data.py src/prediction.py src/
COPY api/ api/
COPY models/transfer/best.keras models/transfer/classes.json models/transfer/

# Dossier du journal des prédictions, accessible en écriture (Hugging Face lance l'appli sans droits root)
RUN mkdir -p /app/logs && chmod 777 /app/logs

# Hugging Face Spaces attend le port 7860
EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
