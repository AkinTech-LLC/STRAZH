@echo off
chcp 65001 >nul 2>&1
title Strazh - CBA

cd /d "%~dp0"

if not exist "main.py" (
    echo ERROR: main.py not found.
    echo Make sure start.bat is in the program folder.
    pause
    exit /b 1
)

python --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON=python
    goto :run
)

py --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON=py
    goto :run
)

echo ERROR: Python not found.
echo Install Python 3.9+ from https://www.python.org/downloads/
echo Check "Add Python to PATH" during installation.
pause
exit /b 1

:run
%PYTHON% main.py

if %errorlevel% neq 0 (
    echo.
    echo Program exited with error. Fix options:
    echo   1. Run install.bat first
    echo   2. Reinstall Python with tkinter (full installation)
    echo   3. Run: pip install -r requirements.txt --upgrade
    echo.
    pause
)
