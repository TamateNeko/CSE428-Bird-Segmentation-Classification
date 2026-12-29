#!/usr/bin/env bash
# Step 0 setup for Google Colab / Kaggle / Linux + NVIDIA CUDA.
# Torch is already installed with CUDA there - this script does NOT reinstall it.
# Usage (from anywhere inside the repo):  bash scripts/setup_env.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
echo "=== CSE428 Step 0: Colab / Kaggle (CUDA) environment setup ==="
echo "Repo: $REPO_ROOT"
echo "Python: $PYTHON_BIN"

"$PYTHON_BIN" - <<'PY'
import sys
if not ((3, 10) <= sys.version_info[:2] < (3, 14)):
    raise SystemExit(
        "Unsupported Python %d.%d (need 3.10-3.13)." % sys.version_info[:2]
    )
print("Python version OK:", sys.version.split()[0])
PY

echo "--- Pre-existing torch (must stay CUDA) ---"
"$PYTHON_BIN" - <<'PY'
try:
    import torch, torchvision
    print("torch:", torch.__version__)
    print("torchvision:", torchvision.__version__)
    cuda = torch.cuda.is_available()
    print("CUDA available:", cuda)
    if not cuda:
        print("WARNING: no CUDA GPU is visible right now.")
        print("  On Colab: Runtime -> Change runtime type -> GPU.")
        print("  On Kaggle: Settings -> Accelerator -> GPU T4 x2 / P100.")
    elif torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except ImportError as exc:
    print("WARNING: torch/torchvision not found in this environment:", exc)
    print("  On Colab/Kaggle torch should be preinstalled - do not run this script on bare CPU machines.")
    raise SystemExit(1)
PY

echo "--- Installing project in editable mode + dev tools ---"
"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -e ".[dev]"

echo "--- Verification ---"
"$PYTHON_BIN" - <<'PY'
import torch, torchvision, birdseg
print("torch:", torch.__version__, "| torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
print("birdseg:", birdseg.__file__)
if torch.cuda.is_available():
    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print("CUDA matmul smoke test: OK (mean =", float(y.mean()), ")")
else:
    print("WARNING: CUDA is not available - check the notebook accelerator setting.")
    raise SystemExit(1)
PY

echo "Setup complete."
