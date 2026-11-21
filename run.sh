#!/usr/bin/env bash
# Lanzador de un clic (Linux/macOS): crea entorno, instala, entrena si hace falta y abre la app.
set -e
cd "$(dirname "$0")"
echo "=== Predictor de readmision hospitalaria ==="

command -v python3 >/dev/null || { echo "Python 3.10+ no encontrado."; exit 1; }

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/3] Creando entorno virtual e instalando dependencias..."
    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip -q
    .venv/bin/python -m pip install -r requirements.txt
fi

if [ ! -f "models/model_pipeline.joblib" ]; then
    echo "[2/3] Entrenando el modelo (solo la primera vez; descarga el dataset)..."
    .venv/bin/python -m src.train
fi

echo "[3/3] Abriendo la aplicacion..."
.venv/bin/python -m streamlit run app/streamlit_app.py
