@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" ejecutar_rbf_windows.py --base Segment0 --estado
if errorlevel 1 (echo ERROR: revisar terminal. & pause & exit /b 1)
pause
