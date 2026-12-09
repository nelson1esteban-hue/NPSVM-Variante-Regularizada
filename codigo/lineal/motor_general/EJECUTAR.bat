@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo EXPERIMENTO LINEAL FORMAL - NPSVM NUEVO.
".venv\Scripts\python.exe" -u ejecutar.py
if errorlevel 1 (echo ERROR EN EJECUCION. Revisa salida.) else (echo EJECUCION FINALIZADA.)
pause
