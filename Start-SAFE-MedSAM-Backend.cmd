@echo off
setlocal enableextensions
title SAFE-MedSAM Backend Launcher

echo ==================================================
echo   SAFE-MedSAM Integrated Research Backend (Local)
echo ==================================================

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%.") do set "REPO_WIN=%%~fI"
if not exist "%REPO_WIN%\runtime" mkdir "%REPO_WIN%\runtime"

where wsl >nul 2>nul
if errorlevel 1 (
  echo [ERROR] WSL is not available. Install Ubuntu WSL2 first.
  pause
  exit /b 1
)

for /f "delims=" %%W in ('wsl -e wslpath -a "%REPO_WIN%"') do set "REPO_WSL=%%W"
if not defined SAFE_MEDSAM_PORT set "SAFE_MEDSAM_PORT=8000"

echo [1/4] Checking port %SAFE_MEDSAM_PORT% availability...
netstat -ano | findstr /R ":%SAFE_MEDSAM_PORT% .*LISTENING" >nul 2>nul
if not errorlevel 1 (
  echo [ERROR] Port %SAFE_MEDSAM_PORT% is already in use. Set SAFE_MEDSAM_PORT to another port and retry.
  pause
  exit /b 1
)

echo [2/4] Launching SAFE-MedSAM checks and server via WSL...
wsl -e bash "%REPO_WSL%/scripts/win_launch_backend.sh" "%REPO_WSL%" "%SAFE_MEDSAM_PORT%"
if errorlevel 1 (
  echo [ERROR] Backend launch failed. Inspect runtime\backend.log
  pause
  exit /b 1
)

echo.
echo   Backend URL : http://127.0.0.1:%SAFE_MEDSAM_PORT%
echo   Swagger UI  : http://127.0.0.1:%SAFE_MEDSAM_PORT%/docs
echo   Stop script : Stop-SAFE-MedSAM-Backend.cmd
echo.
pause
