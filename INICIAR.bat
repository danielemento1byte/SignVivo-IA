@echo off
setlocal
title SenaViva AI
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\SenaVivaAI\venv\Scripts\python.exe"
if not exist "%PY%" goto sin_entorno
"%PY%" main.py %*
if errorlevel 1 pause
exit /b %errorlevel%
:sin_entorno
echo Primero abre INSTALAR.bat
pause
exit /b 1
