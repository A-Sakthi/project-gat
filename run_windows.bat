@echo off
REM ST-GAT IDS Dashboard - Windows Run Script
REM Run this as Administrator for packet capture

echo ========================================
echo ST-GAT Intrusion Detection System
echo ========================================
echo.

REM Check for Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    echo [*] Activating virtual environment...
    call venv\Scripts\activate.bat
) else (
    echo [*] No virtual environment found. Using system Python.
)

REM Check for required packages
echo [*] Checking dependencies...
pip show flask >nul 2>&1
if errorlevel 1 (
    echo [*] Installing dependencies...
    pip install -r requirements.txt
)

REM Check for Npcap (required for packet capture on Windows)
echo.
echo [!] Note: Packet capture on Windows requires Npcap
echo     Download from: https://npcap.com/
echo     Install with "WinPcap API-compatible Mode" enabled
echo.

REM Run the dashboard
echo [*] Starting ST-GAT IDS Dashboard...
echo [*] Open http://localhost:5000 in your browser
echo.
echo [!] For real packet capture, run this script as Administrator
echo.

python run_dashboard.py

pause
