@echo off
setlocal
title SenaViva AI - Instalacion
cd /d "%~dp0"
echo Instalando SenaViva AI. Se necesita Internet solo esta vez.
py -3.11 -c "import struct,sys; sys.exit(0 if struct.calcsize('P')==8 else 1)" >nul 2>&1
if errorlevel 1 goto sin_python
rem MediaPipe no funciona si la ruta del entorno tiene tildes o la letra enie
set "ENTORNO=%~dp0.venv"
py -3.11 -c "import os,sys; sys.exit(0 if os.getcwd().isascii() else 1)"
if errorlevel 1 set "ENTORNO=%LOCALAPPDATA%\SenaVivaAI\venv"
echo Entorno aislado: "%ENTORNO%"
if not exist "%ENTORNO%\Scripts\python.exe" py -3.11 -m venv "%ENTORNO%"
if errorlevel 1 goto fallo
"%ENTORNO%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto fallo
"%ENTORNO%\Scripts\python.exe" main.py --diagnostico --sin-camara
if errorlevel 1 goto fallo
echo.
echo Instalacion terminada. Abre INICIAR.bat
pause
exit /b 0
:sin_python
echo.
echo Falta Python 3.11 de 64 bits. Instalalo desde https://www.python.org/downloads/release/python-3119/
echo y vuelve a abrir INSTALAR.bat.
pause
exit /b 1
:fallo
echo.
echo La instalacion no termino. Revisa el mensaje anterior y tu conexion a Internet.
pause
exit /b 1
