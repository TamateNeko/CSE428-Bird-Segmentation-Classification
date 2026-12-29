<#
.SYNOPSIS
  Step 0 setup for Windows 11 + Intel Arc B580 (XPU PyTorch).

.DESCRIPTION
  Creates a Python 3.13 virtual environment (.venv) at the repository root,
  installs the Intel GPU (XPU) build of torch/torchvision, then installs the
  project in editable mode with dev tools. Verifies torch.xpu is available.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1
#>
param(
    [string]$PythonVersion = "3.13"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

Push-Location $RepoRoot
try {
    Write-Host "=== CSE428 Step 0: Windows + Intel XPU environment setup ===" -ForegroundColor Cyan

    if (-not (Test-Path $VenvPython)) {
        Write-Host "[1/4] Creating .venv with Python $PythonVersion..."
        $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
        if ($pyLauncher) {
            & py "-$PythonVersion" -m venv $VenvDir
        } else {
            & python -m venv $VenvDir
        }
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
            throw "Could not create the virtual environment. Install Python $PythonVersion first."
        }
    } else {
        Write-Host "[1/4] Reusing existing .venv"
    }

    Write-Host "[2/4] Upgrading pip/setuptools/wheel..."
    & $VenvPython -m pip install --upgrade pip setuptools wheel
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

    Write-Host "[3/4] Installing Intel XPU torch + torchvision (from the XPU wheel index)..."
    Write-Host "      NOTE: plain 'pip install torch' gives the wrong build for this machine."
    & $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
    if ($LASTEXITCODE -ne 0) { throw "XPU torch installation failed." }

    Write-Host "[4/4] Installing the project in editable mode with dev tools..."
    & $VenvPython -m pip install -e ".[dev]"
    if ($LASTEXITCODE -ne 0) { throw "Editable project installation failed." }

    Write-Host "`n--- Verification ---"
    $verify = @'
import sys
import torch
import torchvision
import birdseg

print("Python:", sys.version.split()[0])
print("torch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("birdseg:", birdseg.__file__)
print("CUDA available:", torch.cuda.is_available())

xpu_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
print("XPU available:", xpu_ok)
if xpu_ok:
    print("XPU device count:", torch.xpu.device_count())
    print("XPU device:", torch.xpu.get_device_name(0))
    print("XPU properties:", torch.xpu.get_device_properties(0))
    x = torch.randn(1024, 1024, device="xpu")
    y = x @ x
    torch.xpu.synchronize()
    print("XPU matmul smoke test: OK (mean =", float(y.mean()), ")")
else:
    print("WARNING: Intel XPU is not available.")
    print("  - Did you install the XPU wheels (index-url .../whl/xpu), not the default torch wheel?")
    print("  - Update the Intel Arc B580 driver (Windows 11) and reboot.")
    raise SystemExit(1)
'@
    # Pipe the check through stdin: Windows PowerShell 5.1 strips embedded quotes from -c arguments.
    $verify | & $VenvPython -
    if ($LASTEXITCODE -ne 0) { throw "Verification failed (XPU not usable)." }

    Write-Host "`nSetup complete. Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Green
}
finally {
    Pop-Location
}
