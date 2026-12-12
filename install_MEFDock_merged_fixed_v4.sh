#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV_NAME="${1:-MEFDock}"
ENV_FILE="${2:-$ROOT/MEFDock_merged_base.yaml}"
REQ_FILE="${3:-$ROOT/requirements.txt}"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: bash install_MEFDock_merged_fixed_v4.sh [env-name [conda-yaml [requirements]]]"
    echo "Creates a Linux CUDA environment with PyTorch 2.4.1 and CUDA 12.4 wheels."
    exit 0
fi

command -v conda >/dev/null || { echo "Install Conda before running this script." >&2; exit 2; }
[[ -f "$ENV_FILE" ]] || { echo "Conda environment file not found: $ENV_FILE" >&2; exit 2; }
[[ -f "$REQ_FILE" ]] || { echo "Requirements file not found: $REQ_FILE" >&2; exit 2; }

source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '$1 !~ /^#/ {print $1}' | grep -Fx "$ENV_NAME" >/dev/null; then
    echo "Conda environment '$ENV_NAME' already exists. Pass a new environment name." >&2
    exit 2
fi

conda env create -n "$ENV_NAME" -f "$ENV_FILE"
conda activate "$ENV_NAME"

python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu124
python -m pip install --only-binary=:all: --no-index --no-deps \
    -f 'https://data.pyg.org/whl/torch-2.4.0+cu124.html' \
    pyg-lib==0.4.0+pt24cu124 \
    torch-scatter==2.1.2+pt24cu124 \
    torch-sparse==0.6.18+pt24cu124 \
    torch-cluster==1.6.3+pt24cu124 \
    torch-spline-conv==1.2.2+pt24cu124
python -m pip install -r "$REQ_FILE"
python -m pip install --no-deps -e "$ROOT"
python -m pip check

python - <<'PY'
import e3nn
import lightning.pytorch
import rdkit
import torch
import torch_cluster
import torch_geometric
import torch_scatter

import MEFDock

if torch.__version__.split("+")[0] != "2.4.1" or torch.version.cuda != "12.4":
    raise SystemExit(f"Expected PyTorch 2.4.1/CUDA 12.4; got {torch.__version__}/{torch.version.cuda}")
print(f"MEFDock {MEFDock.__version__}; CUDA device available: {torch.cuda.is_available()}")
PY
printf 'Activate the environment with: conda activate %s\n' "$ENV_NAME"
