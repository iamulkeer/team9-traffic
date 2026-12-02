#!/bin/bash
# Step 2 of Part 1: check that torch cu128 sees the GPU, live, on the DEBUG slice (1g.20gb).
# The notebook itself can never see the GPU (torch.cuda.is_available() is False there).
#   bash slurm/debug_gpu_check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
srun --gres=gpu:1g.20gb:1 --time=00:05:00 python tools/check_gpu.py
