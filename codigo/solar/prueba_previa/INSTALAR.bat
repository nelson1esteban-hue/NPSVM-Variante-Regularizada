@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 (
    python -c "import sys;assert sys.version_info[:2]==(3,12)"
    if errorlevel 1 (echo Instala Python 3.12 de 64 bits & pause & exit /b 1)
    python -m venv .venv
    if errorlevel 1 (pause & exit /b 1)
  )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (pause & exit /b 1)
".venv\Scripts\python.exe" -c "import cvxpy,osqp,imblearn;print(cvxpy.installed_solvers())"
if errorlevel 1 (pause & exit /b 1)
echo Instalacion completada.
pause
