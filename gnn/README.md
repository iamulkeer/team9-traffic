# Part 4: Graph neural networks (STGCN, Graph WaveNet)

Speed forecasts for every sensor 5–60 min ahead from the road graph, turned into calibrated
congestion probabilities, a top-10 risk list, risk maps, and a view of the road relationships Graph WaveNet learns.
Everything follows [contracts v1](../contracts/CONTRACTS.md): data, split, windows and labels come from
`data_etl.dataset`, metrics from `eval`.

## Results: test split (shared `eval`)

| Dataset | Model | MAE 15 / 30 / 45 / 60 min | PR-AUC congestion 15 / 60 min (exported) |
| --- | --- | --- | --- |
| METR-LA | Graph WaveNet | **2.69 / 3.07 / 3.31 / 3.49** | **0.923 / 0.848** |
| METR-LA | STGCN | 2.73 / 3.10 / 3.33 / 3.51 | 0.918 / 0.838 |
| METR-LA | LightGBM (baseline) | 3.05 / 3.48 / 3.70 / 3.85 | 0.907 / 0.831 |
| METR-LA | Persistence (baseline) | 3.49 / 4.19 / 4.80 / 5.35 | 0.853 / 0.590 |
| PEMS-BAY | Graph WaveNet | **1.30 / 1.63 / 1.81 / 1.94** | **0.943 / 0.854** |
| PEMS-BAY | STGCN | 1.35 / 1.67 / 1.84 / 1.95 | 0.941 / 0.852 |
| PEMS-BAY | LightGBM (baseline) | 1.41 / 1.77 / 1.95 / 2.06 | 0.938 / 0.844 |
| PEMS-BAY | Persistence (baseline) | 1.59 / 2.17 / 2.63 / 3.04 | 0.882 / 0.529 |
| Baku-Sim (km/h) | Graph WaveNet | 9.75 / 9.81 / 9.83 / 9.92 | **0.711 / 0.692** |
| Baku-Sim (km/h) | STGCN | **9.64 / 9.73 / 9.82 / 9.92** | 0.709 / 0.691 |
| Baku-Sim (km/h) | LightGBM (baseline) | 11.13 / 11.17 / 11.08 / 11.22 | 0.692 / 0.677 |
| Baku-Sim (km/h) | Persistence (baseline) | 13.19 / 13.45 / 13.55 / 13.72 | 0.528 / 0.476 |

Graph WaveNet matches the published numbers on both datasets (METR-LA 2.69 / 3.07 / 3.53, PEMS-BAY
1.30 / 1.63 / 1.95 at 15 / 30 / 60 min).
Full tables: `outputs/gnn/<dataset>/results_table.md` and `congestion_table.md` (written by `gnn.export`);
the write-up is in [docs/gnn_report.md](../docs/gnn_report.md).

## Files

| File | What |
| --- | --- |
| `data.py` | input encoding (scaled speed + time of day), GPU window batcher over contract origins, paths |
| `graph.py` | normalized graph matrices (Chebyshev basis for STGCN, forward/backward transitions for Graph WaveNet) |
| `models/stgcn.py`, `models/gwnet.py` | the models, pure PyTorch (no PyG) |
| `train.py` | training with checkpoint every epoch, `--resume`, `--ckpt-dir`, early stopping, MLflow |
| `congestion.py` | forecast-only calibrated probability for all 12 steps (input to the stack); congestion analysis (onset, calendar prior) |
| `stack.py` | the exported `p_congested`: LightGBM on the GNN forecast + recent speeds + calendar, fitted on val (`GNN_PROBA=calibrated` for the forecast-only one) |
| `export.py` | `forecast.parquet` (contract) + `topk.parquet`, metrics and tables |
| `analysis.py` | robustness: day-block bootstrap intervals, gap to LightGBM, error by traffic regime, onset PR-AUC of every model |
| `viz.py` | learned-adjacency heatmap / map / statistics, risk map HTML |
| `__init__.py` | `gnn.predict(x_hist, adj, dataset, model)` (contract section 5) |
| `../configs/gnn/*.yaml` | hyperparameters (paper defaults) per model × dataset |
| `../tests/test_gnn.py` | windows vs contract, shapes, train → resume → export → predict on `mock-la` |

## Run

```bash
# laptop (throttled: GPU ~50 % busy, low priority)
OMP_NUM_THREADS=2 nice -n 19 python -m gnn.train --config configs/gnn/gwnet_metr-la.yaml --throttle 1.0
python -m gnn.congestion --dataset metr-la --model gwnet
python -m gnn.stack --dataset metr-la --model gwnet        # exported p_congested (fit on val)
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

GPU time at full speed on a laptop RTX 4050 (an A100 slice is faster): METR-LA STGCN ≈ 22 s/epoch, Graph WaveNet
≈ 62 s/epoch, both early-stop around 60–70 epochs (≈ 25 min / ≈ 1 h). PEMS-BAY STGCN ≈ 55 s/epoch × 59 epochs
(≈ 55 min), Graph WaveNet ≈ 169 s/epoch × 74 epochs (≈ 3.5 h).

## Notes

- **The METR-LA checkpoints** were trained on 2026-12-14, before this repo existed. They used the DCRNN split by sample: training targets end at step 23,996 and validation targets at 27,410. The contract test split starts at 27,418, so the test data was never seen. The checkpoints were re-scored on the contract split with `--eval-only`. Their `run.json` keeps the original speed scaler (58.58 ± 12.83), and scaler.json gives the same value.
- **The PEMS-BAY checkpoints** were trained on the contract split directly (2026-12-16/17). `data/processed/pems-bay` was built with `data_etl.benchmarks` from a local copy of `distances_bay_2017.csv` with a `from,to,cost` header added (the original file has none, so `make etl` fails with `KeyError: 'from'`).
- **`p_congested`** (exported since Dec 18) is the stacked probability (`gnn/stack.py`): a LightGBM classifier on the GNN forecast, the last hour of speeds, the neighbours' speed and the calendar frequency, fitted on val. It beats LightGBM's own classifier at every horizon on both datasets (PR-AUC, AUROC, F1, precision@10; day-block bootstrap intervals in `docs/gnn_report.md` §5.5). The forecast-only calibrated probability (isotonic on `(threshold − ŷ) / validation MAE`) is its input and the fallback for a run without a stack (`GNN_PROBA=calibrated`).
- **The learned adjacency** of Graph WaveNet is dense and long-range. Only 7 % (METR-LA) / 6 % (PEMS-BAY) of its 300 strongest links are road-graph neighbours, and their median length is the same as for random sensor pairs (10 km). It captures network-wide co-movement, not hidden roads.
- **Baku-Sim:** trained with `configs/gnn/{gwnet,stgcn}_baku-sim.yaml` (same settings as METR-LA, speed + time of day). The simulated speeds are noisy, so errors are high for every model; see report §5.6. `gnn.predict` raises `NotImplementedError` for a dataset without a trained model (the demo then falls back to the baselines).
