@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u cap6_rbf.py --modo autoprueba
exit /b %errorlevel%
