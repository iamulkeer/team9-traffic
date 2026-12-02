#!/bin/bash
# CPU job without a GPU slice: ETL, SARIMA/LightGBM baselines, Baku-Sim (SUMO), DQN.
# The notebook has only 1 CPU core and 6 GB RAM, so anything heavier than a quick test goes here.
#
#   sbatch --job-name=baku_sim slurm/cpu_template.sh python -m baku_sim.generate --net sim/baku.net.xml --days 60 --jobs 8
#
# Limits: <= 8 CPUs, <= 32 GB RAM, <= 8 h. Longer work: split it (e.g. --days in chunks).
# If the server refuses jobs without --gres, use the debug slice instead (< 30 min):
#   sbatch --gres=gpu:1g.20gb:1 --time=00:30:00 slurm/cpu_template.sh ...
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
TEAM_ROOT=${TEAM_ROOT:-/data/teams/team9}
cd "${REPO:-$SLURM_SUBMIT_DIR}"
mkdir -p logs
if [[ -n "${VENV:-}" ]]; then source "$VENV/bin/activate"; fi
export MLFLOW_TRACKING_URI="file:$TEAM_ROOT/mlruns"
export TEAM9_DATA="$TEAM_ROOT/data"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "[$(date)] job=$SLURM_JOB_ID node=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?}"
"$@"
echo "[$(date)] done"
