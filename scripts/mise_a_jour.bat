@echo off
REM Chaque semaine : regle les paris fictifs passes et propose ceux des matchs a venir
chcp 65001 >nul
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
python -m vbet.cli update
pause
