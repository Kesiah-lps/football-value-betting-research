@echo off
REM Installation du moteur de value betting (a lancer une fois). Prerequis : Python 3.10+
chcp 65001 >nul
cd /d "%~dp0\.."
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
if not exist .venv (%PY% -m venv .venv || (echo Echec creation venv & pause & exit /b 1))
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt || (echo Echec installation & pause & exit /b 1)
python -m pip install -e . --no-deps >nul
python -m pytest -q
echo.
echo Installation terminee. Etape suivante : scripts\telecharger.bat
pause
