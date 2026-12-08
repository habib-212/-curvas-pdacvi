# Setup CURVAS-PDACVI environment (CUDA PyTorch + SimpleITK + NiBabel + SciPy)
$ErrorActionPreference = "Stop"

Write-Host "=== CURVAS-PDACVI Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv")) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        Write-Host "Creating .venv with uv..." -ForegroundColor Yellow
        uv venv .venv --python 3.11
    } else {
        Write-Host "Creating .venv with python -m venv..." -ForegroundColor Yellow
        python -m venv .venv
    }
}

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host "Installing CUDA-enabled PyTorch..." -ForegroundColor Yellow
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $VenvPython torch --index-url https://download.pytorch.org/whl/cu124
    uv pip install --python $VenvPython -r requirements.txt
    uv pip install --python $VenvPython -e . --no-deps
} else {
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    & $VenvPython -m pip install -r requirements.txt
    & $VenvPython -m pip install -e . --no-deps
}

Write-Host "Hardware-scaled configuration:" -ForegroundColor Cyan
& $VenvPython -m curvas hardware

Write-Host "`nSetup complete! Run .\run_demo.ps1 to test the full pipeline end-to-end." -ForegroundColor Green
