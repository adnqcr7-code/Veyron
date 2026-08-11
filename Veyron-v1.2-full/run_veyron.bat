@echo off
setlocal enabledelayedexpansion
title Veyron - Model Forensics Blind Test
cd /d "%~dp0"

echo ============================================================
echo  VEYRON - Model Forensics Blind Test Launcher
echo ============================================================
echo.

REM --- Check Python is available ---
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH.
    echo Install Python 3.10+ from https://python.org and re-run this file.
    pause
    exit /b 1
)

REM --- Create venv on first run only ---
if not exist ".venv\Scripts\python.exe" (
    echo [setup] First run detected. Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [setup] Installing dependencies... this may take a few minutes.
    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. Check your internet connection.
        pause
        exit /b 1
    )
    echo [setup] Done.
    echo.
)

REM --- Enable fast parallel downloads ---
set HF_HUB_ENABLE_HF_TRANSFER=1

REM --- Run the interactive blind test ---
".venv\Scripts\python.exe" -m veyron.interactive

echo.
pause
