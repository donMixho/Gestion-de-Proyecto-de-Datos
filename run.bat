@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Predictor de readmision hospitalaria ===

where python >nul 2>nul || (echo Python no encontrado. Instala Python 3.10+ desde python.org && pause && exit /b 1)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creando entorno virtual...
    python -m venv .venv || (echo Error creando el entorno && pause && exit /b 1)
    echo Instalando dependencias...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Error instalando dependencias && pause && exit /b 1)
)

if not exist "models\model_pipeline.joblib" (
    echo [2/3] Entrenando el modelo ^(solo la primera vez, descarga el dataset^)...
    ".venv\Scripts\python.exe" -m src.train || (echo Error en el entrenamiento && pause && exit /b 1)
)

echo [3/3] Abriendo la aplicacion en el navegador...
".venv\Scripts\python.exe" -m streamlit run app/streamlit_app.py
pause
