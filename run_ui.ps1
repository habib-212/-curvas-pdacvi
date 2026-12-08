# Launch CURVAS-PDACVI End-to-End Web UI
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & (Join-Path $PSScriptRoot "setup.ps1")
}

Write-Host "Starting CURVAS-PDACVI Web Studio at http://127.0.0.1:8002 ..." -ForegroundColor Cyan
& $VenvPython -m curvas serve --port 8002
