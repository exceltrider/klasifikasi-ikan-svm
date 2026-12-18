@echo off
setlocal
cd /d "%~dp0"

set "PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
set "PYTHON=%~dp0.venv\Scripts\python.exe"
set "APP=%~dp0p13_app_deteksi_ikan.py"

if exist "%PYTHONW%" (
    start "" "%PYTHONW%" "%APP%"
    exit /b 0
)

if exist "%PYTHON%" (
    start "" "%PYTHON%" "%APP%"
    exit /b 0
)

echo [ERROR] Virtual environment .venv tidak ditemukan di folder project.
pause
exit /b 1
