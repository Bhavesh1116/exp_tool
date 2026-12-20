@echo off
title Expedited Appeal FAX Triage Tool - Setup
cd /d "%~dp0"

echo ==================================================
echo   Expedited Appeal FAX Triage Tool - One-Click Setup
echo ==================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10+ ^(check "Add Python to PATH"^) and run Setup_Tool.bat again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment ^(.venv^)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Virtual environment ^(.venv^) already exists.
)

echo [2/3] Installing required Python packages...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check your internet connection and try again.
    pause
    exit /b 1
)

echo [3/3] Checking Tesseract OCR...
if exist "C:\Program Files\Tesseract-OCR\tesseract.exe" (
    echo [OK] Tesseract OCR found at C:\Program Files\Tesseract-OCR\tesseract.exe
) else (
    where tesseract >nul 2>&1
    if errorlevel 1 (
        echo [WARNING] Tesseract OCR not found!
        echo Please install Tesseract OCR locally before running the tool.
    ) else (
        echo [OK] Tesseract OCR found on PATH.
    )
)

echo.
echo ==================================================
echo   Setup Complete! Double-click Run_Tool.bat to start.
echo ==================================================
pause
