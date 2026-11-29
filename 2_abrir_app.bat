@echo off
chcp 65001 > nul
cd /d "%~dp0"
title 2 - Abrir aplicacion (prediccion de readmision)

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

echo ================================================
echo   2. Abriendo la aplicacion en el navegador
echo      http://localhost:8501
echo   Para cerrarla presiona Ctrl+C en esta ventana.
echo ================================================
echo.
REM El "echo." responde la pregunta inicial de correo de Streamlit para que no se detenga.
echo. | "%PY%" -m streamlit run app/streamlit_app.py
if errorlevel 1 (
    echo.
    echo [ERROR] La aplicacion se cerro con un error. Si falta el modelo, ejecuta 1_instalar_todo.bat
    echo         o 3_reentrenar_modelo.bat.
)
echo.
pause
