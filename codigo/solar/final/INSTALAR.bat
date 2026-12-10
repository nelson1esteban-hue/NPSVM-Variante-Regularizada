@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto instalar
py -3.12 -m venv .venv
if not errorlevel 1 goto instalar
python -c "import sys;assert sys.version_info[:2]==(3,12)"
if errorlevel 1 (echo Instala Python 3.12 de 64 bits & exit /b 1)
python -m venv .venv
if errorlevel 1 exit /b 1
:instalar
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -c "import cvxpy,osqp,imblearn;assert 'CLARABEL' in cvxpy.installed_solvers();print(cvxpy.installed_solvers())"
if errorlevel 1 exit /b 1
echo Instalacion completada.
