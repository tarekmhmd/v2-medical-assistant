@echo off
:: ============================================================
:: Medical AI Assistant - Safe Server Runner (Minimal Version)
:: ============================================================
:: Simplified script for quick server start with basic safety.
:: For full reliability, use start_server.bat instead.
:: ============================================================

title Medical AI Server
color 0A

:: Get project directory
set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"

echo ============================================================
echo   Medical AI Assistant - Safe Server Start
echo ============================================================
echo.

:: Quick checks
if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found!
    echo [ERROR] Run setup.bat first.
    pause
    exit /b 1
)

if not exist "backend\app.py" (
    echo [ERROR] Backend not found!
    pause
    exit /b 1
)

:: Ensure logs directory
if not exist "logs" mkdir logs

:: Kill existing process on port 5000
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5000 " ^| findstr "LISTENING" 2^>nul') do (
    echo [INFO] Killing existing process on port 5000 (PID %%a)
    taskkill /PID %%a /F >nul 2>&1
)

:: Wait for port release
timeout /t 2 /nobreak >nul

:: Activate and run
call venv\Scripts\activate.bat
echo.
echo [INFO] Starting server on port 5000...
echo [INFO] Press Ctrl+C to stop
echo.
python backend\app.py

pause