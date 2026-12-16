# Part 4: Graph neural networks (STGCN, Graph WaveNet)

Speed forecasts for every sensor 5–60 min ahead from the road graph, turned into calibrated
congestion probabilities, a top-10 risk list, risk maps, and a view of the road relationships Graph WaveNet learns.
Everything follows [contracts v1](../contracts/CONTRACTS.md): data, split, windows and labels come from
`data_etl.dataset`, metrics from `eval`.

## Results: METR-LA test split (shared `eval`)

| Model | MAE 15 / 30 / 45 / 60 min | PR-AUC congestion 15 / 60 min |
| --- | --- | --- |
| Graph WaveNet | **2.69 / 3.07 / 3.31 / 3.49** | 0.899 / 0.786 |
| STGCN | 2.73 / 3.10 / 3.33 / 3.51 | 0.893 / 0.778 |
| LightGBM (baseline) | 3.05 / 3.48 / 3.70 / 3.85 | 0.907 / 0.831 |
| Persistence (baseline) | 3.49 / 4.19 / 4.80 / 5.35 | 0.853 / 0.590 |

The Graph WaveNet numbers match the published ones (2.69 / 3.07 / 3.53 at 15 / 30 / 60 min).
Full tables: `outputs/gnn/metr-la/results_table.md` and `congestion_table.md` (written by `gnn.export`);
the write-up is in [docs/gnn_report.md](../docs/gnn_report.md).

## Files

| File | What |
| --- | --- |
| `data.py` | input encoding (scaled speed + time of day), GPU window batcher over contract origins, paths |
| `graph.py` | normalized graph matrices (Chebyshev basis for STGCN, forward/backward transitions for Graph WaveNet) |
| `models/stgcn.py`, `models/gwnet.py` | the models, pure PyTorch (no PyG) |
| `train.py` | training with checkpoint every epoch, `--resume`, `--ckpt-dir`, early stopping, MLflow |
| `congestion.py` | calibrated `p_congested` for all 12 steps; congestion analysis (onset, calendar prior) |
| `export.py` | `forecast.parquet` (contract) + `topk.parquet`, metrics and tables |
| `viz.py` | learned-adjacency heatmap / map / statistics, risk map HTML |
| `__init__.py` | `gnn.predict(x_hist, adj, dataset, model)` (contract section 5) |
| `../configs/gnn/*.yaml` | hyperparameters (paper defaults) per model × dataset |
| `../tests/test_gnn.py` | windows vs contract, shapes, train → resume → export → predict on `mock-la` |

## Run

```bash
# laptop (throttled: GPU ~50 % busy, low priority)
OMP_NUM_THREADS=2 nice -n 19 python -m gnn.train --config configs/gnn/gwnet_metr-la.yaml --throttle 1.0
python -m gnn.congestion --dataset metr-la --model gwnet
python -m gnn.viz --dataset metr-la --model gwnet          # --risk-only for stgcn
python -m gnn.export --dataset metr-la --models gwnet stgcn

# server: smoke test on the debug slice first, then book the GPU sheet and submit
srun --gres=gpu:1g.20gb:1 --time=00:20:00 python -m gnn.train \
    --config configs/gnn/gwnet_pems-bay.yaml --max-epochs 1 --ckpt-dir /tmp/gnn_smoke
CKPT_DIR=/data/teams/team9/checkpoints/gnn/pems-bay/gwnet \
    sbatch --job-name=gwnet_bay --time=06:00:00 slurm/train_template.sh \
    python -m gnn.train --config configs/gnn/gwnet_pems-bay.yaml
# post-processing on the server reads $GNN_CKPT_ROOT and writes $TEAM9_OUTPUTS:
export GNN_CKPT_ROOT=/data/teams/team9/checkpoints/gnn TEAM9_OUTPUTS=/data/teams/team9/outputs
```

Run folder `$GNN_CKPT_ROOT/<dataset>/<model>/` (default `checkpoints/gnn/...`): `config.yaml`, `run.json`
(features, scaler pinned at training time), `log.csv`, `last.pt`, `best.pt`, `pred_{val,test}.npz`,
`prob_{val,test}.npz`, `calibration.npz`, `metrics.csv`, `congestion_metrics.json`, `reliability_test.png`.

GPU time at full speed (A100 slice is faster than this): METR-LA STGCN ≈ 22 s/epoch, Graph WaveNet ≈ 62 s/epoch,
both early-stop around 60–70 epochs (≈ 25 min / ≈ 1 h). PEMS-BAY ≈ 2.4× per epoch.

## Notes

- **The METR-LA checkpoints** were trained on 2026-12-14, before this repo existed. They used the DCRNN split by sample: training targets end at step 23,996 and validation targets at 27,410. The contract test split starts at 27,418, so the test data was never seen. The checkpoints were re-scored on the contract split with `--eval-only`. Their `run.json` keeps the original speed scaler (58.58 ± 12.83), and scaler.json gives the same value.
- **`p_congested`** is the forecast-only calibrated probability: isotonic regression on `(threshold − ŷ) / validation MAE`, fitted on val. On roads that are free-flowing now, the "+prior" variant adds the calendar frequency and the current state. It raises 60-min onset PR-AUC from 0.55 to 0.62, but it is reported in `congestion_table.md` only and is not exported.
- **The learned adjacency** of Graph WaveNet is dense and long-range. Only 7 % of its 300 strongest links are road-graph neighbours, and their median length is the same as for random sensor pairs (10 km). It captures network-wide co-movement, not hidden roads.
- **Baku-Sim:** `gnn.predict` raises `NotImplementedError` (so the demo falls back to the baselines) until a model is trained on `baku-sim`. Training uses the same command with `--dataset baku-sim`; add `flow` and `occupancy` to `features` if wanted.
