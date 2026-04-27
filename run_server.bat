@echo off
cd /d E:\project 2
call venv\Scripts\activate
uvicorn backend.app:app --host 0.0.0.0 --port 8000
pause
