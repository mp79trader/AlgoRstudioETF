@echo off
setlocal ENABLEDELAYEDEXPANSION

REM start_app.bat - Ejecuta la app FastAPI localmente
set "PROJ=%~dp0"
pushd "%PROJ%"

REM 1) Verificar Python
where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
  echo No se encontro Python en PATH. Instale Python 3.10+ desde https://www.python.org/downloads/
  pause
  exit /b 1
)

REM 2) Crear entorno virtual .venv si no existe
if not exist .venv (
  echo Creando entorno virtual .venv ...
  python -m venv .venv
)

REM 3) Activar venv e instalar dependencias
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt

REM 4) Iniciar servidor
echo Iniciando servidor en http://127.0.0.1:8000 ...
start "ETF Strategy Pro" cmd /c "call .venv\Scripts\activate.bat && uvicorn app:app --host 127.0.0.1 --port 8000 --reload"

REM 5) Abrir navegador
powershell -NoProfile -Command "Start-Sleep -Seconds 2; Start-Process 'http://127.0.0.1:8000'" >nul 2>nul

popd
pause
