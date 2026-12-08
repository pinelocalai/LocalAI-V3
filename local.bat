@echo off
chcp 65001 >nul
title VoiceStudio-Edge - Confidential Film ADR Workstation (LocalAI_V3)
cd /d "%~dp0"

echo.
echo ====================================================================
echo   VoiceStudio-Edge: Confidential Film ADR Workstation (LocalAI_V3)
echo ====================================================================
echo.

if not exist ".\.venv\Scripts\python.exe" (
    echo [INFO] First-time run detected. Running automatic out-of-the-box setup...
    powershell -ExecutionPolicy Bypass -File ".\setup_windows.ps1"
)

if exist ".\.venv\Scripts\python.exe" (
    ".\.venv\Scripts\python.exe" ".\tools\download_models.py"
    ".\.venv\Scripts\python.exe" ".\main.py"
) else (
    echo [ERROR] Python virtual environment setup did not complete.
    echo Please ensure Python 3.10+ is installed and run setup_windows.ps1.
    pause
)
