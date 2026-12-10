@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" auditar_solar.py --anterior
if errorlevel 1 (echo ERROR & exit /b 1)
