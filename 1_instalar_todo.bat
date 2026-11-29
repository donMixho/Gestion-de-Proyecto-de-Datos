@echo off
chcp 65001 > nul
cd /d "%~dp0"
title 1 - Instalar todo (prediccion de readmision)

echo ================================================
echo   1. Instalacion completa del proyecto
echo ================================================
echo.

REM ---- 1. Python instalado, en el PATH y en version 3.11 o superior ----
python --version > nul 2>&1
if errorlevel 1 goto sin_python
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" > nul 2>&1
if errorlevel 1 goto python_antiguo
goto python_ok

:sin_python
echo [ERROR] No se encontro Python en este computador o no esta en el PATH.
echo.
echo   1. Descargalo desde https://www.python.org/downloads/ (version 3.11 o superior).
echo   2. Durante la instalacion marca la casilla "Add Python to PATH".
echo   3. Cierra esta ventana y vuelve a ejecutar 1_instalar_todo.bat.
echo.
pause
exit /b 1

:python_antiguo
for /f "delims=" %%v in ('python --version') do set VERSION_PY=%%v
echo [ERROR] Se encontro %VERSION_PY%, pero el proyecto necesita Python 3.11 o superior
echo         (numpy 2.4 y las demas versiones fijadas en requirements.txt no se instalan en 3.10).
echo         Instala una version nueva desde https://www.python.org/downloads/ y vuelve a intentarlo.
echo.
pause
exit /b 1

:python_ok
for /f "delims=" %%v in ('python --version') do echo Usando %%v
echo.

REM ---- 2. Entorno virtual y dependencias ----
REM Siempre se usa el Python del venv por ruta completa (no streamlit.exe ni pip.exe): si la carpeta
REM del proyecto se copio o movio, esos .exe siguen apuntando a la carpeta original.
set "PY=%CD%\venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [1/4] Creando entorno virtual "venv"...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual.
        pause
        exit /b 1
    )
    goto venv_listo
)
findstr /I /C:"VIRTUAL_ENV=%CD%\venv" "venv\Scripts\activate.bat" > nul 2>&1
if errorlevel 1 (
    echo [1/4] El entorno "venv" fue creado en otra carpeta ^(proyecto copiado o movido^).
    echo       Reparando sus rutas para esta carpeta...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] No se pudo reparar el entorno virtual. Borra la carpeta venv y vuelve a ejecutar.
        pause
        exit /b 1
    )
) else (
    echo [1/4] El entorno virtual "venv" ya existe y apunta a esta carpeta.
)

:venv_listo
call "venv\Scripts\activate.bat"

echo [2/4] Actualizando pip e instalando requirements.txt. Puede tardar unos minutos...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto error_pip
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto error_pip
goto verificar_modelo

:error_pip
echo.
echo [ERROR] Fallo la instalacion de dependencias. Revisa tu conexion a internet
echo         y vuelve a ejecutar 1_instalar_todo.bat (retoma donde quedo).
pause
exit /b 1

:verificar_modelo
REM ---- 3. Modelo entrenado (models\*.joblib) ----
set FALTA_MODELO=0
if not exist "models\*.joblib" set FALTA_MODELO=1
if not exist "models\optimal_threshold.json" set FALTA_MODELO=1
if not exist "models\eval_predictions.csv" set FALTA_MODELO=1
if "%FALTA_MODELO%"=="0" (
    echo [3/4] Modelo entrenado encontrado en models\.
    goto pruebas
)
echo [3/4] No hay modelo entrenado. Descargando datos y entrenando...
echo       Solo ocurre la primera vez y tarda un par de minutos.
"%PY%" src/train.py
if errorlevel 1 (
    echo.
    echo [ERROR] El entrenamiento fallo. Revisa los mensajes anteriores.
    pause
    exit /b 1
)

:pruebas
REM ---- 4. Pruebas automaticas ----
echo.
echo [4/4] Ejecutando las pruebas automaticas (python -m pytest)...
echo.
"%PY%" -m pytest
if errorlevel 1 (
    echo.
    echo [ATENCION] La instalacion termino, pero algunas pruebas fallaron.
    echo            Revisa el detalle de arriba antes de usar la aplicacion.
) else (
    echo.
    echo ================================================
    echo   Todo listo. Abre la aplicacion con 2_abrir_app.bat
    echo ================================================
)
echo.
pause
