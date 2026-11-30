@echo off
REM Demonstration hors ligne : vrais resultats, cotes SIMULEES
chcp 65001 >nul
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
python -m vbet.cli demo
pause
