@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "VENV_PYTHON=%SCRIPT_DIR%.venv\Scripts\pythonw.exe"
set "APP=%SCRIPT_DIR%app.py"

for /f "tokens=*" %%i in ('ffmpeg -version 2^>^&1') do (
    echo %%i
)

if not exist "%VENV_PYTHON%" (
    echo Virtual environment not found.
    echo Please run setup.ps1 first:
    echo   Right-click setup.ps1 ^> Run with PowerShell
    pause
    exit /b 1
)

"%VENV_PYTHON%" "%APP%"
endlocal
