@echo off
title AI-Driven Phishing Detection & Campaign Simulation SOC
echo =====================================================================
echo   AI-Driven Phishing Detection ^& Campaign Simulation Framework
echo   Starting GoPhish (:3333) + SMTP Trap (:1025) + React SOC (:8765)
echo =====================================================================
echo.

rem Machine-specific settings (e.g. the GoPhish folder) live in local_config.bat,
rem which is NOT committed to git. Example contents:
rem     set "GOPHISH_DIR=C:\path\to\gophish-v0.12.1-windows-64bit"
if exist "local_config.bat" call "local_config.bat"

if defined GOPHISH_DIR (
    set "GOPHISH_DB_PATH=%GOPHISH_DIR%\gophish.db"
    if exist "%GOPHISH_DIR%\gophish.exe" (
        echo Starting GoPhish Server at http://127.0.0.1:3333 ...
        start "GoPhish Server (http://127.0.0.1:3333)" /D "%GOPHISH_DIR%" cmd /k ".\gophish.exe"
    )
) else (
    echo GOPHISH_DIR is not set - skipping GoPhish. See README for how to set it.
)

start "Safe SMTP Trap (127.0.0.1:1025)" cmd /k ".\.venv\Scripts\python.exe backend\services\safe_smtp_trap.py"
timeout /t 2 /nobreak >nul

echo Starting FastAPI Server and React SOC Dashboard at http://127.0.0.1:8765 ...
start "" http://127.0.0.1:8765
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8765
