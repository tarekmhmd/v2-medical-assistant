@echo off
:: ============================================================
:: Medical AI Assistant - Windows Auto-Start Script
:: ============================================================
:: This script is designed to be placed in the Windows Startup folder
:: to automatically start the server when Windows boots.
::
:: INSTALLATION:
::   1. Press Win+R
::   2. Type: shell:startup
::   3. Press Enter
::   4. Create a shortcut to this file in that folder
::      OR copy this file there
::
:: The server will start automatically when you log in to Windows.
:: ============================================================

:: Set project directory (change this if you move the project)
set "PROJECT_DIR=E:\project 2"

:: Change to project directory
cd /d "%PROJECT_DIR%"

:: Check if project exists
if not exist "%PROJECT_DIR\start_server.bat" (
    echo [ERROR] Project not found at: %PROJECT_DIR%
    timeout /t 10
    exit /b 1
)

:: Start the main server script
call "%PROJECT_DIR%\start_server.bat"
