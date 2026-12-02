#!/bin/bash
# Run ONCE (Part 1) in the JupyterLab terminal. The team already has its own virtual
# environment: `pip install` there installs for all five of us, so nobody repeats this.
#   bash tools/setup_env.sh
set -euo pipefail
TEAM_ROOT=${TEAM_ROOT:-/data/teams/team9}

mkdir -p "$TEAM_ROOT"/{data,mlruns,checkpoints,videos,shared,outputs}

# 1) PyTorch for CUDA 12.8 (matches the server driver). The default `pip install torch`
#    pulls a newer CUDA build and fails with "NVIDIA driver is too old".
if python -c "import torch, sys; sys.exit(0 if (torch.version.cuda or '').startswith('12.8') else 1)" 2>/dev/null; then
    echo "torch cu128 already installed"
else
    pip uninstall -y torch torchvision 2>/dev/null || true
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi

# 2) Project + extras (baselines, mlflow, dashboard, sumo, dev tools)
pip install -e ".[all]"

# 3) Libraries for Parts 2 and 5 (installed AFTER torch so they reuse it)
pip install ultralytics lap "stable-baselines3>=2.3" sumo-rl pettingzoo gymnasium

# 4) torch must still be the cu128 build (some packages try to replace it)
python - <<'EOF'
import torch
assert (torch.version.cuda or "").startswith("12.8"), f"torch was replaced: {torch.__version__}"
print("torch", torch.__version__, "cuda", torch.version.cuda, "- OK (GPU is visible only inside Slurm jobs)")
EOF

pip cache purge || true   # pip cache counts against the 180 GB disk limit
pre-commit install || true
echo "Next: bash slurm/debug_gpu_check.sh"
