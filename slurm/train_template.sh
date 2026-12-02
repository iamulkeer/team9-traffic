#!/bin/bash
# ---------------------------------------------------------------------------
# team9 GPU training template (AI Academy GPU server, see docs/CLUSTER.md).
#
# Usage (from the repo root, in the JupyterLab terminal):
#   sbatch --job-name=gwnet_metr slurm/train_template.sh \
#       python -m gnn.train --config configs/gwnet_metr.yaml
#
# Server rules this template follows:
#   * one fast slice 2g.20gb (20 GB, 2/7 A100); the team may run ONE such job at a time
#   * --time <= 08:00:00; a job starts only if the remaining GPU budget (145 h) covers --time,
#     so ask for what you really need (override: sbatch --time=02:00:00 ...)
#   * <= 8 CPUs and 32 GB RAM per job (default 4 / 16 GB)
#   * longer training = checkpoint + resubmit. This template resubmits itself 5 min before the
#     time limit (at most MAX_RESUBMITS times, default 2), the new job resumes from last.pt.
#
# Contract for YOUR training script (Parts 2-5):
#   * accept  --ckpt-dir DIR  and save DIR/last.pt at least once per epoch
#   * accept  --resume        and continue from DIR/last.pt if it exists
#     (if training had already finished, just exit 0)
#   * log to MLflow (MLFLOW_TRACKING_URI is exported below)
# Write your slot in the GPU booking sheet and tell the team BEFORE you submit.
# ---------------------------------------------------------------------------
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@300

set -uo pipefail

TEAM_ROOT=${TEAM_ROOT:-/data/teams/team9}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
RUN_NAME=${SLURM_JOB_NAME:-run}
CKPT_DIR=${CKPT_DIR:-$TEAM_ROOT/checkpoints/$RUN_NAME}
MAX_RESUBMITS=${MAX_RESUBMITS:-2}

mkdir -p "$REPO/logs" "$CKPT_DIR"
cd "$REPO"
# The team's virtual environment is inherited from the terminal you ran sbatch in.
# Activate another one only if you set VENV explicitly.
if [[ -n "${VENV:-}" ]]; then source "$VENV/bin/activate"; fi

export MLFLOW_TRACKING_URI="file:$TEAM_ROOT/mlruns"
export TEAM9_DATA="$TEAM_ROOT/data"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

echo "[$(date)] job=$SLURM_JOB_ID name=$RUN_NAME node=$(hostname) resubmits_left=$MAX_RESUBMITS"
nvidia-smi -L || true

resubmit() {
    if (( MAX_RESUBMITS > 0 )); then
        echo "[$(date)] time limit close -> resubmitting (left: $((MAX_RESUBMITS - 1)))"
        sbatch --dependency=afterany:"$SLURM_JOB_ID" --job-name="$RUN_NAME" \
            --time="$(squeue -h -j "$SLURM_JOB_ID" -o %l)" \
            --export=ALL,MAX_RESUBMITS=$((MAX_RESUBMITS - 1)),CKPT_DIR="$CKPT_DIR" \
            "$REPO/slurm/train_template.sh" "${CMD[@]}"
    else
        echo "[$(date)] time limit close, no resubmits left (MAX_RESUBMITS=0)"
    fi
}
trap resubmit USR1

CMD=("$@")
RESUME_FLAG=()
if [[ -f "$CKPT_DIR/last.pt" ]]; then
    RESUME_FLAG=(--resume)
    echo "[$(date)] found $CKPT_DIR/last.pt -> resuming"
fi

# Run in background + wait, so the USR1 trap fires immediately; wait again after the trap.
"${CMD[@]}" --ckpt-dir "$CKPT_DIR" ${RESUME_FLAG[@]+"${RESUME_FLAG[@]}"} &
PID=$!
while kill -0 "$PID" 2>/dev/null; do
    wait "$PID"
done
wait "$PID"
code=$?
echo "[$(date)] finished with code $code"
exit $code
