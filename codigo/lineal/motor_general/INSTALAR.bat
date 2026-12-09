@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === INSTALACION DE NPSVM NUEVO ===
py -3.12 --version >nul 2>&1
if not errorlevel 1 (set "PY=3.12") else (
  py -3.11 --version >nul 2>&1
  if not errorlevel 1 (set "PY=3.11") else (
    echo ERROR: No encontre Python 3.12 ni 3.11.
    pause
    exit /b 1
  )
)
echo Se usara Python %PY%
if not exist ".venv\Scripts\python.exe" (
  py -%PY% -m venv .venv
  if errorlevel 1 (pause & exit /b 1)
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (pause & exit /b 1)
".venv\Scripts\python.exe" -c "import cvxpy as c;print('Optimizadores disponibles:',c.installed_solvers())"
if errorlevel 1 (pause & exit /b 1)
echo INSTALACION FINALIZADA.
pause
