@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -m nflapp.cli update
pause
