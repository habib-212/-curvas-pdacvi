# End-to-End Smoke Test on Synthetic Multi-Rater 3D CT + 5-Vessel Data
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & (Join-Path $PSScriptRoot "setup.ps1")
}

Write-Host "1/5 Generating synthetic 3D multi-rater PDAC + 5-vessel cases..." -ForegroundColor Cyan
& $VenvPython -m curvas synth --out-dir .\data\synthetic --cases 4

Write-Host "2/5 Training 3D Multi-Rater ResUNet (fast smoke mode)..." -ForegroundColor Yellow
& $VenvPython -m curvas train --data-dir .\data\synthetic --out-dir .\checkpoints_demo --epochs 4 --fast

Write-Host "3/5 Calibrating temperature T* to minimize 5-rater ECE..." -ForegroundColor Cyan
& $VenvPython -m curvas calibrate --data-dir .\data\synthetic --checkpoint-dir .\checkpoints_demo

Write-Host "4/5 Evaluating all official CURVAS-PDACVI metrics..." -ForegroundColor Cyan
& $VenvPython -m curvas evaluate --data-dir .\data\synthetic --checkpoint-dir .\checkpoints_demo --all

Write-Host "5/5 Running Grand Challenge /input -> /output inference test..." -ForegroundColor Cyan
$env:CURVAS_INPUT_DIR = (Join-Path $PSScriptRoot "data\gc_test\input")
$env:CURVAS_OUTPUT_DIR = (Join-Path $PSScriptRoot "data\gc_test\output")
$env:CURVAS_CHECKPOINT_DIR = (Join-Path $PSScriptRoot "checkpoints_demo")
& $VenvPython inference.py

Write-Host "`nAll 5 end-to-end stages completed! Outputs in .\data\gc_test\output\images\" -ForegroundColor Green
