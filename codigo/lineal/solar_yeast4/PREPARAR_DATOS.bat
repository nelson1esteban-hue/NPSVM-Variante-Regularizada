@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Ejecuta INSTALAR.bat primero & exit /b 1)
".venv\Scripts\python.exe" -u PREPARAR_DATOS.py %*
exit /b %errorlevel%
