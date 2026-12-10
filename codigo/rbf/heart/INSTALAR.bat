@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 (echo Instala Python 3.12 primero. & pause & exit /b 1)
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (pause & exit /b 1)
".venv\Scripts\python.exe" -c "import osqp; print('OSQP:',osqp.__version__)"
if errorlevel 1 (pause & exit /b 1)
echo INSTALACION COMPLETA
pause
