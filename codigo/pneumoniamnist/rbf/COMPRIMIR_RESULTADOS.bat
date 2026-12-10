@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u comprimir.py
exit /b %errorlevel%
