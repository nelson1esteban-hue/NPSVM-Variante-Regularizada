@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" AUTOPRUEBA.py
if errorlevel 1 (
  echo FALLO LA PRUEBA. NO EJECUTAR EL EXPERIMENTO.
  pause
  exit /b 1
)
echo PRUEBA APROBADA.
pause
