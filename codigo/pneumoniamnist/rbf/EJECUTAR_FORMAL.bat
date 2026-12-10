@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u cap6_rbf.py --modo formal --hilos 2 %*
exit /b %errorlevel%
