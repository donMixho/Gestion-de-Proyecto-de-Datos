@echo off
chcp 65001 > nul
cd /d "%~dp0"
title Predictor de readmision hospitalaria

echo ==============================================
echo   Predictor de readmision hospitalaria
echo ==============================================
echo.

REM ---- 1. Verificar Python 3.10 o superior ----
python --version > nul 2>&1
if errorlevel 1 goto sin_python
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" > nul 2>&1
if errorlevel 1 goto sin_python
goto python_ok

:sin_python
echo [ERROR] No se encontro Python 3.10 o superior.
echo.
echo   1. Descargalo desde https://www.python.org/downloads/
echo   2. Durante la instalacion marca la casilla "Add Python to PATH".
echo   3. Cierra esta ventana y vuelve a abrir iniciar_proyecto.bat.
echo.
pause
exit /b 1

:python_ok
REM ---- 2. Entorno virtual ----
if exist "venv\Scripts\activate.bat" goto activar_venv

echo [1/3] Creando entorno virtual "venv"...
python -m venv venv
if errorlevel 1 (
    echo [ERROR] No se pudo crear el entorno virtual.
    pause
    exit /b 1
)
call "venv\Scripts\activate.bat"
echo Instalando dependencias. Puede tardar unos minutos...
python -m pip install --upgrade pip -q
pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Fallo la instalacion de dependencias. Revisa tu conexion a internet.
    REM Se borra el entorno incompleto para que el proximo intento reinstale todo.
    call "venv\Scripts\deactivate.bat" > nul 2>&1
    rmdir /s /q venv
    pause
    exit /b 1
)
goto verificar_modelo

:activar_venv
call "venv\Scripts\activate.bat"

:verificar_modelo
REM ---- 3. Modelo entrenado ----
set FALTA_MODELO=0
if not exist "models\model_pipeline.joblib" set FALTA_MODELO=1
if not exist "models\optimal_threshold.json" set FALTA_MODELO=1
if not exist "models\eval_predictions.csv" set FALTA_MODELO=1
if "%FALTA_MODELO%"=="0" goto iniciar_app

echo [2/3] No hay modelo entrenado. Descargando datos y entrenando...
echo       Solo ocurre la primera vez y tarda un par de minutos.
python src/train.py
if errorlevel 1 (
    echo.
    echo [ERROR] El entrenamiento fallo. Revisa los mensajes anteriores.
    pause
    exit /b 1
)

:iniciar_app
REM ---- 4. Abrir la aplicacion (el "echo." responde la pregunta de correo de Streamlit) ----
echo [3/3] Abriendo la aplicacion en el navegador...
echo       Para cerrarla presiona Ctrl+C en esta ventana.
echo.
echo. | python -m streamlit run app/streamlit_app.py --browser.gatherUsageStats false
echo.
pause
