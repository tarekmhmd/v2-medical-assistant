@echo off
chcp 65001 >nul

cd /d E:\project 2

echo ============================================================
echo  Medical AI Assistant - Production Server
echo ============================================================
echo.

:: Activate virtual environment
call venv\Scripts\activate

echo Starting server in production mode (port 5000)...
echo.

:: Use Flask directly (WSGI, not ASGI)
python run_server.py

echo.
echo Server stopped.
pause
