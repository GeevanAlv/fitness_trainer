@echo off
title AI Fitness Trainer - OpenCV Desktop Mode
cd /d "%~dp0"
echo ============================================================
echo   MEMULAI AI FITNESS TRAINER (MODE JENDELA OPENCV MURNI)
echo ============================================================
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" desktop_cv.py
) else (
    python desktop_cv.py
)
pause
