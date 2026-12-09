@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -u ejecutar_rbf.py --base %* --reintentar-fallidas
if errorlevel 1 (echo ERROR: revisar terminal. & pause & exit /b 1)
pause
