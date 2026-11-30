@echo off
REM Telecharge resultats + cotes (football-data.co.uk) depuis 2015 pour les championnats de config\settings.yaml
chcp 65001 >nul
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
python -m vbet.cli download
pause
