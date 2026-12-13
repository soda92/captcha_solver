# Build the VONE text solver sidecar for Windows.
#
# 1) Export the ONNX model (on any machine with torch + onnx):
#      uv run --no-dev python -m solver.export_vone --out dist\vone.onnx
#    That writes dist\vone.onnx and dist\vone.onnx.json.
#
# 2) On Windows (Python 3.9+):
#      pip install pyinstaller onnxruntime numpy pillow
#      .\scripts\package_vone_solver.ps1
#
# The result is a small one-file solver plus the model metadata; torch is NOT
# needed on the worker.

param(
    [string]$Out = "dist\vone-solver"
)

$ErrorActionPreference = "Stop"
$model = "dist\vone.onnx"
$meta = "dist\vone.onnx.json"
if (-not (Test-Path $model)) {
    throw "$model is missing; run: uv run --no-dev python -m solver.export_vone --out $model"
}
if (-not (Test-Path $meta)) {
    throw "$meta is missing; re-run the export"
}

pyinstaller --onefile --clean --name vone-solve solver\vone_standalone.py
if ($LASTEXITCODE -ne 0) { throw "pyinstaller failed" }

New-Item -ItemType Directory -Force -Path $Out | Out-Null
Copy-Item "dist\vone-solve.exe" $Out -Force
Copy-Item $model $Out -Force
Copy-Item $meta $Out -Force

Write-Host ""
Write-Host "Wrote $Out\vone-solve.exe (+ vone.onnx, vone.onnx.json)"
Write-Host "vpnc:"
Write-Host "  --captcha-cmd `"$Out\vone-solve.exe`""
Write-Host "Wails:"
Write-Host "  VPNGUI_CAPTCHA_TEXT_SOLVER=exec:$Out\vone-solve.exe --json"
Write-Host "  VPNGUI_CAPTCHA_TEXT_MIN_CONFIDENCE=0.5"
