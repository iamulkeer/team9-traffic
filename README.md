# team9 — AI-Based Traffic Congestion Prediction & Intelligent Traffic Light Optimization

Video → CV (counts, density, speed) → features → 15–60 min forecast (LSTM / Transformer / GNN)
→ RL traffic-light control → metrics → Streamlit dashboard.

| Part | Owner | Folder |
|---|---|---|
| 1. Data, platform, integration, dashboard | Ulkar | `data_etl/ eval/ baselines/ baku_sim/ pipeline/ dashboard/ slurm/ tools/` |
| 2. Computer vision | | `cv/` |
| 3. Time-series (LSTM, Transformer) | | `ts/` |
| 4. GNN | | `gnn/` |
| 5. SUMO + RL | | `rl/`, `sim/` |

**Read first:** [`contracts/CONTRACTS.md`](contracts/CONTRACTS.md) (all file formats and function signatures)
and [`docs/GPU_RULES.md`](docs/GPU_RULES.md).

## Quick start (laptop, CPU, no real data needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
python -m data_etl.mocks --out data/mock              # mocks of every format + mock dataset
pytest                                               # 11 tests
python -m pipeline.run_demo --config configs/demo.yaml --serve   # whole demo + dashboard
```
Without Baku-Sim the demo falls back to `mock-la`; without Parts 2–5 each stage falls back to mocks /
baselines and `outputs/demo/manifest.json` records what was real.

## AI Academy GPU server (see [`docs/CLUSTER.md`](docs/CLUSTER.md))

JupyterLab over WireGuard, team folder `/data/teams/team9`, one shared team Python env.
The notebook has 1 CPU / 6 GB and **no GPU**; GPU = Slurm only, one `2g.20gb` slice per team at a time,
≤ 8 h per job, 145 h team budget. **Never commit the access file** (VPN key + token).

```bash
cd /data/teams/team9 && git clone <repo> code && cd code
bash tools/setup_env.sh                    # once: torch cu128 into the team env + project
bash slurm/debug_gpu_check.sh              # srun on the debug slice 1g.20gb: torch.cuda.is_available()
bash tools/disk_report.sh                  # daily: 180 GB soft / 200 GB hard
```
Training: `sbatch --job-name=gwnet_metr --time=03:00:00 slurm/train_template.sh python -m gnn.train ...`
(your script must accept `--ckpt-dir` and `--resume`; the template resubmits itself before the time limit).
CPU work (ETL, baselines, SUMO): `sbatch --job-name=etl slurm/cpu_template.sh make etl`.
Book every GPU job in the sheet first ([`docs/GPU_RULES.md`](docs/GPU_RULES.md)).
Dashboard and MLflow UI: run them on your laptop on a copy of `outputs/` / `mlruns/`
(only the JupyterLab port is reachable through the VPN).

## Data

1. **METR-LA / PEMS-BAY** — download `metr-la.h5`, `pems-bay.h5` (links in the DCRNN repo,
   https://github.com/liyaguang/DCRNN → "Data Preparation") into `data/raw/`. Sensor graphs are already in
   `data/raw/sensor_graph/`. Then `make etl`.
2. **Baku-Sim** — Part 5 gives `sim/baku.net.xml`. Calibrate demand on one day, then 60 days:
   ```bash
   python -m baku_sim.generate --net sim/baku.net.xml --days 1 --peak-vph 4000 --out /tmp/cal   # check peak dip
   sbatch --job-name=baku_sim slurm/cpu_template.sh python -m baku_sim.generate --net sim/baku.net.xml --days 60 --jobs 8
   python -m baku_sim.convert --raw data/baku_sim_raw
   ```
   Fallback / smoke test without Part 5: `--grid` (4×4 signalised grid). One simulated day ≈ 1 min per CPU,
   so 60 days on 8 CPUs ≈ 10–15 min (a CPU job, never in the notebook).
3. **Baselines** — `sbatch --job-name=baselines slurm/cpu_template.sh make baselines`, or `python -m baselines.run_baselines --dataset metr-la --mlflow` → `outputs/baselines/metr-la/{forecast.parquet, metrics.csv, table.md}`.

## Layout

```
contracts/CONTRACTS.md   formats v1          data_etl/   ETL, dataset reader, mocks
eval/                    shared metrics      baselines/  HA, SARIMA, LightGBM
baku_sim/                SUMO → dataset      pipeline/   run_demo.py orchestrator
dashboard/app.py         Streamlit           slurm/ tools/ configs/ docs/ tests/
```
