@echo off
setlocal enableextensions
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%.") do set "REPO_WIN=%%~fI"
set "PID_FILE=%REPO_WIN%\runtime\backend.pid"

if not exist "%PID_FILE%" (
  echo No runtime\backend.pid found — SAFE-MedSAM backend is not tracked as running.
  pause
  exit /b 0
)

for /f "usebackq delims=" %%P in ("%PID_FILE%") do set "BPID=%%P"
for /f "delims=" %%W in ('wsl -e wslpath -a "%REPO_WIN%"') do set "REPO_WSL=%%W"

echo Stopping ONLY SAFE-MedSAM backend PID %BPID% (if command matches uvicorn backend.main:app)...
wsl -e bash -lc "if ps -p %BPID% -o cmd= 2>/dev/null | grep -q 'backend.main:app'; then kill %BPID%; sleep 1; if ps -p %BPID% >/dev/null 2>&1; then kill -9 %BPID%; fi; echo 'Stopped PID %BPID%.'; else echo 'PID %BPID% is not running backend.main:app — refusing to kill unrelated process.'; fi; rm -f '%REPO_WSL%/runtime/backend.pid'"
pause
