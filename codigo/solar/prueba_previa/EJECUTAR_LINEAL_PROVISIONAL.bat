@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -u CONTROL_SOLAR.py lineal --provisional %*
if errorlevel 1 (echo ERROR & pause & exit /b 1)
