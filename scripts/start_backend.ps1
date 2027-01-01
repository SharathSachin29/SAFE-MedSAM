# Windows PowerShell launcher for SAFE-MedSAM Integrated Backend via Ubuntu WSL2.
# Uses environment variables or .env inside the repository; avoids killing existing port owners.

$ErrorActionPreference = "Stop"
$RepoWin = Split-Path -Parent $PSScriptRoot
$RepoWsl = (wsl -e wslpath -a "$RepoWin").Trim()

if (-not $env:SAFE_MEDSAM_PORT) { $env:SAFE_MEDSAM_PORT = "8000" }
Write-Host "Launching SAFE-MedSAM backend from WSL: $RepoWsl"
Write-Host "Target URL: http://127.0.0.1:$($env:SAFE_MEDSAM_PORT)/docs"
wsl -e bash -lc "cd '$RepoWsl' && bash scripts/start_backend.sh"
