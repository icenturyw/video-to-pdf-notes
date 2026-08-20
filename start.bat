@echo off
chcp 65001 > nul
cd /d "D:\Code\tools\video-to-pdf-notes"

if not exist "data" mkdir data

call .venv\Scripts\activate

python run.py

pause
