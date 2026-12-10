@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" PRUEBA_AGRUPACION.py
if errorlevel 1 (echo ERROR: revisar terminal. & pause & exit /b 1)
".venv\Scripts\python.exe" AUTOPRUEBA.py
if errorlevel 1 (echo ERROR: revisar terminal. & pause & exit /b 1)
".venv\Scripts\python.exe" -u ejecutar_rbf_windows.py --base Titanic --piloto
if errorlevel 1 (echo ERROR: revisar terminal. & pause & exit /b 1)
pause
