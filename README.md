# team9 — AI-Based Traffic Congestion Prediction & Intelligent Traffic Light Optimization

Video → CV (counts, density, speed) → features → 15–60 min forecast (LSTM / Transformer / GNN)
→ RL traffic-light control → metrics → Streamlit dashboard.

| Part | Owner | Folder |
|---|---|---|
| 1. Data, platform, integration, dashboard | Ulkar | `data_etl/ eval/ baselines/ baku_sim/ pipeline/ dashboard/ slurm/ tools/` |
| 2. Computer vision | | `cv/` |
| 3. Time-series (LSTM, GRU, Transformer, PatchTST) | | `ts/` |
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

## Part 3: time-series forecasting (`ts/`)

**Task.** From the last hour of speeds on a road, predict its speed and its congestion probability
15, 30, 45 and 60 minutes ahead. Four neural networks share the same inputs, output layer, loss and
evaluation, and differ only in how they read the hour: LSTM and GRU (memory), Transformer (attention over
5-minute steps), PatchTST (attention over 20-minute blocks). Each road is processed on its own, without the road graph.

**Results.** Test MAE in mph, lower is better; same chronological 70/10/20 split and `eval/` code for all rows.

| Model | METR-LA 15 min | METR-LA 60 min | PEMS-BAY 15 min | PEMS-BAY 60 min |
|---|---|---|---|---|
| **PatchTST** (best of Part 3) | **2.94** | 4.08 | **1.40** | 2.24 |
| LSTM | 2.97 | 4.16 | 1.43 | 2.40 |
| GRU | 2.97 | 4.18 | 1.43 | 2.45 |
| Transformer | 2.97 | 4.23 | 1.41 | 2.26 |
| LightGBM (best baseline) | 3.05 | **3.85** | 1.41 | **2.06** |
| Historical average | 4.19 | 4.19 | 2.63 | 2.63 |
| Persistence | 3.49 | 5.35 | 1.59 | 3.04 |
| *Graph WaveNet (Part 4)* | *2.69* | *3.49* | *1.30* | *1.94* |

Bold: best without the road graph. All tables and graphs: [`docs/ts_results/`](docs/ts_results/README.md).

**Conclusions**
- PatchTST is the best of the four networks at every horizon on both datasets.
- At 15 minutes it beats LightGBM on METR-LA and ties on PEMS-BAY. At 45 and 60 minutes LightGBM is better.
  A likely reason is that LightGBM also gets the usual weekly speed and the neighbouring roads as inputs.
- Graph WaveNet has the lowest error everywhere, which suggests that the road network helps.
- The main weakness is jams that have not started yet: 60 minutes ahead, PatchTST finds 23% (METR-LA) and
  36% (PEMS-BAY) of them, LightGBM 43% and 55%.

**Limits.** One training run per model and no hyperparameter search, so very small gaps may be chance. On METR-LA the
Transformer had 10 epochs and the others 20; on PEMS-BAY all had 10.

```bash
python -m ts.train --dataset metr-la --model patchtst --epochs 20   # add --resume to continue a stopped run
make ts-report ts-plots DATASET=metr-la                             # tables and figures in outputs/ts/metr-la/
```

## Layout

```
contracts/CONTRACTS.md   formats v1          data_etl/   ETL, dataset reader, mocks
eval/                    shared metrics      baselines/  HA, SARIMA, LightGBM
baku_sim/                SUMO → dataset      pipeline/   run_demo.py orchestrator
ts/                      LSTM … PatchTST     gnn/        STGCN, Graph WaveNet
dashboard/app.py         Streamlit           slurm/ tools/ configs/ docs/ tests/
```
