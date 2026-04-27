@echo off
:: ============================================================
:: Medical AI Assistant - Hardened Server Startup Script v2.0
:: ============================================================
:: FEATURES:
::   - Auto-restart on crash (5 second delay)
::   - Offline-ready (no internet required)
::   - Port cleanup before start
::   - Crash logging to logs/errors.log
::   - Duplicate process protection
::   - Clear status display with local IP
::   - Windows Startup folder compatible
:: ============================================================

setlocal enabledelayedexpansion

title Medical AI Assistant Server
color 0A

:: ============================================================
:: CONFIGURATION
:: ============================================================
set "PROJECT_DIR=%~dp0"
set "PORT=5000"
set "RESTART_DELAY=5"
set "LOG_DIR=%PROJECT_DIR%logs"
set "ERROR_LOG=%LOG_DIR%\errors.log"
set "SERVER_LOG=%LOG_DIR%\server.log"
set "PID_FILE=%LOG_DIR%\server.pid"
set "LOCK_FILE=%LOG_DIR%\server.lock"

:: Change to project directory
cd /d "%PROJECT_DIR%"

:: ============================================================
:: PHASE 1: DUPLICATE PROCESS PROTECTION
:: ============================================================
if exist "%LOCK_FILE%" (
    echo [WARNING] Another server instance may be running
    echo [INFO] Lock file found: %LOCK_FILE%
    echo.
    choice /C YN /M "Force start anyway? (Y/N)"
    if errorlevel 2 (
        echo [INFO] Server start cancelled.
        pause
        exit /b 0
    )
    echo [INFO] Removing stale lock file...
    del "%LOCK_FILE%" 2>nul
)

:: Create lock file
echo %DATE% %TIME% > "%LOCK_FILE%"

:: ============================================================
:: PHASE 2: ENSURE LOG DIRECTORY EXISTS
:: ============================================================
if not exist "%LOG_DIR%" (
    echo [INFO] Creating logs directory...
    mkdir "%LOG_DIR%"
)

:: ============================================================
:: PHASE 3: DISPLAY STARTUP BANNER
:: ============================================================
cls
echo ============================================================
echo   Medical AI Assistant - Server Launcher v2.0
echo ============================================================
echo.
echo [INFO] Project Directory: %PROJECT_DIR%
echo [INFO] Port: %PORT%
echo [INFO] Log Directory: %LOG_DIR%
echo.

:: ============================================================
:: PHASE 4: PREREQUISITE CHECKS (OFFLINE SAFE)
:: ============================================================
echo [PHASE 1] Checking prerequisites...

:: Check virtual environment
if not exist "venv\Scripts\activate.bat" (
    call :log_error "Virtual environment not found"
    echo [ERROR] Virtual environment not found!
    echo [ERROR] Please run setup.bat first.
    goto :cleanup_and_exit
)
echo   [OK] Virtual environment found

:: Check Python in venv
if not exist "venv\Scripts\python.exe" (
    call :log_error "Python not found in virtual environment"
    echo [ERROR] Python not found in venv!
    goto :cleanup_and_exit
)
echo   [OK] Python found

:: Check backend app
if not exist "backend\app.py" (
    call :log_error "Backend app.py not found"
    echo [ERROR] backend\app.py not found!
    goto :cleanup_and_exit
)
echo   [OK] Backend application found

:: ============================================================
:: PHASE 5: OFFLINE MODE - CHECK LOCAL ASSETS
:: ============================================================
echo.
echo [PHASE 2] Checking local assets (offline mode)...

:: Check TinyLlama model
set "MODEL_OK=1"
if not exist "TinyLlama\model.safetensors" (
    echo   [WARNING] TinyLlama model not found (chatbot will be limited)
    set "MODEL_OK=0"
) else (
    echo   [OK] TinyLlama model found
)

:: Check vector database
if not exist "data\vector_db\vectors.faiss" (
    echo   [WARNING] Vector database not found (chatbot will be limited)
    set "MODEL_OK=0"
) else (
    echo   [OK] Vector database found
)

:: Check checkpoints
if not exist "checkpoints\skin_model_cls_seg_trained.pth" (
    echo   [WARNING] Skin model checkpoint not found
) else (
    echo   [OK] Skin model found
)

if not exist "checkpoints\lab_model_cls_seg_trained.pth" (
    echo   [WARNING] Lab model checkpoint not found
) else (
    echo   [OK] Lab model found
)

if not exist "checkpoints\sound_model_cls_seg_trained.pth" (
    echo   [WARNING] Sound model checkpoint not found
) else (
    echo   [OK] Sound model found
)

if "%MODEL_OK%"=="0" (
    echo.
    echo [NOTICE] Some models are missing. Server will start with limited functionality.
    echo [NOTICE] This is OK for offline use - cached models will still work.
)

:: ============================================================
:: PHASE 6: PORT CLEANUP
:: ============================================================
echo.
echo [PHASE 3] Cleaning up port %PORT%...

:: Kill any process using port 5000
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%PORT% " ^| findstr "LISTENING"') do (
    echo   [INFO] Found process using port %PORT%: PID %%a
    taskkill /PID %%a /F >nul 2>&1
    if !errorlevel! equ 0 (
        echo   [OK] Terminated process %%a
    ) else (
        echo   [WARNING] Could not terminate process %%a
    )
)

:: Wait a moment for port to be released
timeout /t 2 /nobreak >nul

:: ============================================================
:: PHASE 7: ACTIVATE VIRTUAL ENVIRONMENT
:: ============================================================
echo.
echo [PHASE 4] Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    call :log_error "Failed to activate virtual environment"
    echo [ERROR] Failed to activate venv!
    goto :cleanup_and_exit
)
echo   [OK] Virtual environment activated

:: ============================================================
:: PHASE 8: GET LOCAL IP ADDRESS
:: ============================================================
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /C:"IPv4"') do (
    set "LOCAL_IP=%%a"
    goto :got_ip
)
:got_ip
set "LOCAL_IP=%LOCAL_IP: =%"

:: ============================================================
:: MAIN LOOP: START SERVER WITH AUTO-RESTART
:: ============================================================
echo.
echo ============================================================
echo   SERVER STARTING
echo ============================================================
echo.
echo   Server URL:     http://localhost:%PORT%
echo   Network URL:    http://%LOCAL_IP%:%PORT%
echo   API Docs:        http://localhost:%PORT%/docs
echo.
echo   Status:         STARTING
echo   Mode:           OFFLINE READY
echo   Auto-restart:   ENABLED
echo.
echo ============================================================
echo   Press Ctrl+C to stop the server
echo ============================================================
echo.

:: Log server start
echo [%DATE% %TIME%] Server starting... >> "%SERVER_LOG%"

:: ============================================================
:: SERVER START LOOP
:: ============================================================
:restart_server

:: Update status
title Medical AI Server - RUNNING (Port %PORT%)

:: Start the Flask server
python backend\app.py 2>&1

:: Capture exit code
set "EXIT_CODE=!errorlevel!"

:: ============================================================
:: CRASH HANDLING
:: ============================================================
if !EXIT_CODE! neq 0 (
    echo.
    echo ============================================================
    echo   SERVER CRASHED
    echo ============================================================
    echo.
    echo   Exit Code: !EXIT_CODE!
    echo   Timestamp: %DATE% %TIME%
    echo.
    
    :: Log the crash
    call :log_error "Server crashed with exit code !EXIT_CODE!"
    
    echo   [INFO] Waiting %RESTART_DELAY% seconds before restart...
    echo   [INFO] Press Ctrl+C within %RESTART_DELAY% seconds to stop.
    echo.
    
    timeout /t %RESTART_DELAY% /nobreak
    
    echo.
    echo [INFO] Restarting server...
    echo.
    goto :restart_server
)

:: ============================================================
:: CLEAN EXIT (Server stopped normally)
:: ============================================================
echo.
echo ============================================================
echo   SERVER STOPPED
echo ============================================================
echo.
echo [%DATE% %TIME%] Server stopped normally >> "%SERVER_LOG%"

:cleanup_and_exit
:: Cleanup lock file
if exist "%LOCK_FILE%" del "%LOCK_FILE%" 2>nul

echo.
echo Press any key to close this window...
pause >nul
exit /b 0

:: ============================================================
:: HELPER: LOG ERROR TO FILE
:: ============================================================
:log_error
echo [%DATE% %TIME%] ERROR: %~1 >> "%ERROR_LOG%"
exit /b 0