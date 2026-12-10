@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -Command "if (!(Test-Path 'resultados_nuevos/LINEAL_FORMAL/Solar/mejores_BACCU_CV10_SELECCION.csv')) {throw 'No existe resultado formal'}; Compress-Archive -Path 'resultados_nuevos/LINEAL_FORMAL/Solar' -DestinationPath 'Resultados_Solar_LINEAL_AUDITADO.zip' -Force"
if errorlevel 1 (echo ERROR & exit /b 1)
