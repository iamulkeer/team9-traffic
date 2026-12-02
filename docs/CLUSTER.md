# Working on the AI Academy GPU server (team9)

Source: *AI Academy GPU Environment: Team Manual* (Nov 23, 2026). The access file with the VPN config
and the workspace token is **private**: never put it in Git or in chats outside the team.

## What we have

| Resource | Value | What it means for us |
|---|---|---|
| Workspace | `/data/teams/team9`, JupyterLab via WireGuard VPN | all data, checkpoints, mlruns live here |
| Disk | 180 GB soft (7 days to clean up), 200 GB hard (writes fail), **no backup** | push code to Git, copy results off the server |
| Python | one team virtual env; `pip install` there installs for all of us | install torch cu128 **once** (`tools/setup_env.sh`) |
| Notebook | 1 CPU, 6 GB RAM, **no GPU** | write code, mocks, tests only. Heavy work → Slurm |
| Fast slice | `--gres=gpu:2g.20gb:1`, 20 GB, 2/7 of an A100, **1 per team at a time** | all training |
| Debug slice | `--gres=gpu:1g.20gb:1`, 1/7 A100, keep jobs < 30 min | smoke tests |
| Job size | ≤ 8 h, ≤ 8 CPUs, ≤ 32 GB RAM (default 4 CPUs / 16 GB) | longer runs = checkpoint + resubmit |
| Queue | ≤ 8 jobs (running + waiting) per team, fair-share order | don't flood the queue |
| GPU budget | **145 h** of fast-slice time for the team; a job starts only if the budget covers its `--time` | ask for realistic `--time` |

## Our GPU plan fits the budget

| Part | Planned | Peak memory | Fits 20 GB? |
|---|---|---|---|
| 1 Integration | 8 h | — | yes |
| 2 CV (YOLO26s, batch 32, AMP) | 34 h | ~10 GB | yes |
| 3 LSTM / Transformer | 30 h | 2–6 GB | yes |
| 4 GNN (GWNet bf16, DCRNN) | 40 h | 6–14 GB | yes (PEMS-BAY: batch 32 + checkpointing) |
| 5 PPO | 12 h | small | yes |
| **Total** | **124 h** | | **21 h reserve** of 145 |

Because only **one** fast-slice job of the team runs at a time, 124 h of GPU work is already ~5 days
of non-stop slice time; with 8 teams sharing 3 slices, expect queue waits on top. Book early and keep jobs short. Everything Part 1 does except
integration runs (ETL, baselines, Baku-Sim) is CPU-only.

## Measured CPU needs (Part 1)

Full-size METR-LA (207 sensors × 34 272 steps): ETL ~5 s / 0.6 GB; HA + SARIMA + LightGBM baselines
~3.5 min on 2 CPUs, **peak 3.4 GB RAM**. PEMS-BAY is ~2.4× larger (≈ 8 GB) → over the notebook's 6 GB,
so baselines always go through `slurm/cpu_template.sh` (8 CPUs, 32 GB). One Baku-Sim day ≈ 1 CPU-minute.

## Commands

```bash
bash tools/setup_env.sh                      # once: torch cu128 + project
bash slurm/debug_gpu_check.sh                # srun on the debug slice: torch.cuda.is_available()
sbatch --job-name=lstm_metr --time=02:00:00 slurm/train_template.sh python -m ts.train ...
sbatch --job-name=etl slurm/cpu_template.sh make etl
squeue --me        # team jobs (R running, PD pending + reason)
sacct -X -S 2026-11-23   # finished jobs, state, run time
tail -f logs/<name>-<jobid>.out
scancel <jobid>
srun --gres=gpu:1g.20gb:1 --time=00:15:00 --pty bash   # interactive; type exit when done!
```

## Things to remember

* `torch.cuda.is_available()` is **False in the notebook** — that's normal. Check it inside srun.
* "NVIDIA driver is too old" → `pip uninstall -y torch` then `bash tools/setup_env.sh`.
* `--output=logs/...`: the `logs/` folder must exist (it is in the repo).
* An interactive `srun --pty bash` slice is charged until you `exit`.
* Dashboard / MLflow UI: only the JupyterLab port is reachable through the VPN. Run them on your
  laptop on a copy of `outputs/` and `mlruns/`, e.g.
  `rsync`/download `outputs/demo` then `streamlit run dashboard/app.py -- --run outputs/demo`.
  (If `jupyter-server-proxy` is available in the team env, `…/team9/proxy/8501/` also works.)
