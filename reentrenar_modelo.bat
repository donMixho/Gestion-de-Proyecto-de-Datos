@echo off
chcp 65001 > nul
cd /d "%~dp0"
title Reentrenar modelo

echo ==============================================
echo   Reentrenar modelo de readmision
echo ==============================================
echo.

if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] No existe el entorno virtual "venv".
    echo Ejecuta primero iniciar_proyecto.bat para crearlo.
    echo.
    pause
    exit /b 1
)

call "venv\Scripts\activate.bat"

echo Entrenando el modelo y regenerando metricas. Puede tardar un par de minutos...
echo.
python src/train.py
if errorlevel 1 (
    echo.
    echo [ERROR] El entrenamiento fallo. Revisa los mensajes anteriores.
) else (
    echo.
    echo Listo. Modelo y metricas actualizados en la carpeta models.
)
echo.
pause
