@echo off
REM Dashboard sur http://127.0.0.1:8502 - laisser cette fenetre ouverte pendant l'utilisation
chcp 65001 >nul
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
python -m vbet.cli dashboard
