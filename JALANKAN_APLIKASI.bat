@echo off
title AI Fitness Trainer - Computer Vision Web Dashboard
cd /d "%~dp0"
echo ============================================================
echo   MEMULAI AI FITNESS TRAINER (COMPUTER VISION STUDIO)
echo ============================================================
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
) else (
    python app.py
)
pause
