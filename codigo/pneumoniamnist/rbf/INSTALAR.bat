@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (echo No se pudo crear .venv. Instale Python 3.12. & exit /b 1)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
exit /b %errorlevel%
