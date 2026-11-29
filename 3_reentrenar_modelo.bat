@echo off
chcp 65001 > nul
cd /d "%~dp0"
title 3 - Reentrenar modelo (prediccion de readmision)

echo ================================================
echo   3. Reentrenar modelo y actualizar metricas
echo ================================================
echo.

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] No existe el entorno virtual "venv".
    echo         Ejecuta primero 1_instalar_todo.bat para instalar el proyecto.
    echo.
    pause
    exit /b 1
)

call "venv\Scripts\activate.bat"
REM Python del venv por ruta completa: funciona aunque la carpeta del proyecto se haya copiado o movido.
set "PY=%CD%\venv\Scripts\python.exe"

echo Entrenando el modelo y regenerando metricas. Puede tardar un par de minutos...
echo.
"%PY%" src/train.py
if errorlevel 1 (
    echo.
    echo [ERROR] El entrenamiento termino con errores. Revisa los mensajes anteriores.
    echo         El modelo anterior en models\ puede haber quedado sin actualizar.
) else (
    echo.
    echo ================================================
    echo   Listo: entrenamiento terminado sin errores.
    echo   Modelo y metricas actualizados en la carpeta models\
    echo ================================================
)
echo.
pause
