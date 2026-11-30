@echo off
REM Rejoue toutes les saisons avec les VRAIES cotes : le modele bat-il le marche ?
chcp 65001 >nul
cd /d "%~dp0\.."
call .venv\Scripts\activate.bat
if not exist data\processed\history.csv (
  echo Pas encore de donnees : telechargement en cours, 2 a 5 minutes...
  python -m vbet.cli download
)
if not exist data\processed\history.csv (
  echo.
  echo ECHEC du telechargement. Verifie ta connexion internet puis relance ce script.
  pause
  exit /b 1
)
echo Calcul du backtest, 1 a 3 minutes...
python -m vbet.cli backtest > reports\dernier_backtest.txt 2>&1
type reports\dernier_backtest.txt
echo.
echo Resultat enregistre dans reports\dernier_backtest.txt
pause
