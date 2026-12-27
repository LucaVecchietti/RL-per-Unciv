@echo off
rem Avvia Unciv 5.0.10-patch1 con il pulsante "Gioca l'agente".
rem Senza argomenti usa partite e impostazioni che stanno sul Desktop; altrimenti la cartella indicata.
set "DATI=%~1"
if "%DATI%"=="" set "DATI=%USERPROFILE%\Desktop"
cd /d "%DATI%" || exit /b 1
start "" javaw "-Dunciv.agent=%~dp0.venv\Scripts\python.exe|%~dp0play_multiplayer.py" "-Dunciv.agent.dir=%~dp0." -jar "%~dp0unciv\Unciv-5.0.10-agente.jar"
