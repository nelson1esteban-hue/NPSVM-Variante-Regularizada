@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -u ejecutar.py --base Solar
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" auditar_solar.py
if errorlevel 1 (echo ERROR & exit /b 1)
