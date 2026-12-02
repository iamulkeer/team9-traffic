# team9 data contracts — v1

Owner: Part 1. Any change → bump the version here, announce in the team chat, update `data_etl/mocks.py`
so the mocks always match. Mocks of every format: `python -m data_etl.mocks --out data/mock`.

Shared folder on the cluster: `/data/teams/team9/` (`data/processed/<dataset>`, `outputs/<part>/<dataset>`, `mlruns/`, `checkpoints/`, `videos/`).
Set `export TEAM9_DATA=/data/teams/team9/data` and load datasets by name.

---

## 1. Processed dataset (Part 1 → Parts 3, 4, 5)

`data/processed/<name>/`, names: `metr-la`, `pems-bay`, `baku-sim` (`mock-la` for tests).

| file | content |
|---|---|
| `X.npy` | float32 `[T, N, F]`, 5-min steps. Channel 0 is **always speed**. `0.0` = missing (METR-LA/PEMS-BAY). Raw units, **not scaled** |
| `labels.npy` | int8 `[T, N]` congestion: `1` congested, `0` free, `-1` unknown (speed missing) |
| `series.parquet` | long table: `timestamp, sensor_id, speed, [flow, occupancy], congested` |
| `graph.npz` | `sensor_ids [N]`, `adj [N,N]` (Gaussian kernel of road distance, σ = std of distances, < 0.1 → 0, directed), `dist [N,N]` metres (inf = unreachable), `lat [N]`, `lon [N]`; Baku-Sim also `edge_id [N]`, `lanes [N]` |
| `splits.json` | `{"train":[0,a], "val":[a,b], "test":[b,T]}` half-open index ranges, chronological 70/10/20 |
| `scaler.json` | `feature_names`, `mean[F]`, `std[F]` from **train only** (speed ignores zeros). Use `(x - mean) / std` |
| `congestion.json` | rule, `freeflow[N]`, `threshold[N]`, `positive_rate_train` |
| `meta.json` | `feature_names`, `speed_unit`, `freq_min`, `start`, `end`, `T`, `N`, `split_times`, `contract_version` |
| `geometry.json` | Baku-Sim only: road polylines `{sensor_id: [[lon, lat], ...]}` for the map |

Features: METR-LA / PEMS-BAY → `[speed, tod, dow]` (speed in **mph**, as in the papers);
Baku-Sim → `[speed, flow, occupancy, tod, dow]` (speed **km/h**, flow veh/h, occupancy %).
`tod` = minute of day / 1440, `dow` = weekday / 7 (Mon = 0).

**Congestion label:** `speed < 0.6 × free-flow`, free-flow = 85th percentile of the sensor's train speeds
(Baku-Sim: only intervals with vehicles on the detector; additionally `occupancy ≥ 5 %`, so a single car
waiting at a red light at night is not "congestion").

**Samples / windows.** Origin index `t`: input `X[t-12 : t]`, target `X[t : t+12, :, 0]`.
Step `k` (1..12) is `5k` minutes ahead → 15/30/45/60 min = steps **3/6/9/12**.
A sample belongs to a split if its whole target window is inside it. Use
`TrafficDataset.origins(split)` — do **not** write your own split logic.
`issue_time = timestamps[t-1]` (last observed step).

```python
from data_etl.dataset import load
ds = load("metr-la")                       # or a path
x, y, origins = ds.windows("train")        # x [S,12,N,F], y [S,12,N]
```

## 2. `forecast.parquet` (Parts 3, 4, baselines → Part 1 eval/dashboard, Part 5 RL)

| column | type | note |
|---|---|---|
| `dataset` | str | `metr-la` / `pems-bay` / `baku-sim` |
| `split` | str | `val` / `test` / `live` |
| `model` | str | `ha, sarima, lightgbm, lstm, gru, transformer, patchtst, stgcn, gwnet, dcrnn` (+ suffix `_seed1` etc.) |
| `issue_time` | timestamp | last observed input step |
| `target_time` | timestamp | `issue_time + horizon_min` |
| `horizon_min` | int16 | 5..60; **15/30/45/60 required** |
| `sensor_id` | str | as in `graph.npz` |
| `y_pred` | float32 | speed, dataset units, **unscaled** |
| `p_congested` | float32 | optional, NaN if none (eval then derives a soft p from speed) |
| `q10, q50, q90` | float32 | optional quantiles |

Write it with `eval.forecast_io.arrays_to_frame(y_pred[S,H,N], ds.issue_times(origins), ds.sensor_ids, model, dataset, split, p_congested=...)`.
Put it at `/data/teams/team9/outputs/<part>/<dataset>/forecast.parquet`.

## 3. `cv_obs.parquet` (Part 2 → Part 1)

One row per `camera × lane × 60-s window`, plus a row with `lane_id = "all"` (camera aggregate).

`window_start, window_end, camera_id, edge_id, lane_id, count_car, count_bus, count_van, count_others,
count_total, density_veh_km, speed_kmh, n_tracks, occupancy`

`cv.infer_video(path, cam_cfg, out_dir) -> {"cv_obs", "annotated_video", "camera_config"}`;
annotated video = mp4 with boxes, track ids and live counts.

## 4. `camera_config.yaml` (Part 2)

```yaml
camera_id: cam01
video: cam01.mp4
fps: 25
image_size: [960, 540]
edge_id: <SUMO edge id the camera watches>   # links CV to Baku-Sim sensor
sensor_id: <column in X.npy>                  # usually == edge_id
rois: [{lane_id: <edge>_0, polygon: [[x,y],...], length_m: 60.0}, ...]
homography: [[...],[...],[...]]               # pixel -> metres, 4-point, 3.5 m lane width
class_names: [car, bus, van, others]
```

## 5. Function interfaces

| part | function | returns |
|---|---|---|
| 2 | `cv.infer_video(path, cam_cfg, out_dir)` | dict of paths (above) |
| 3 | `ts.predict(x_hist[12,N,F], dataset, model)` | `{"y_pred":[12,N], "p_congested":[12,N] or None, "q10","q90"}` |
| 4 | `gnn.predict(x_hist[12,N,F], adj, dataset, model)` | `{"y_pred":[12,N], "p_congested":[12,N]}` |
| 5 | reads `outputs/demo/pcong_for_rl.parquet` (`sensor_id, p_cong_15min..60min`) | writes `rl_eval.csv` |

`x_hist` is in raw units with the same channels as `X.npy`; models scale internally with `scaler.json`.

## 6. `rl_eval.csv` (Part 5 → Part 1)

`scenario (normal|peak|incident), controller (fixed_webster|actuated|max_pressure|dqn|ppo|ppo_forecast),
seed, avg_wait_s, avg_queue_veh, avg_travel_time_s, throughput_veh, episode_sim_s` — 5 seeds × 3 scenarios.

## 7. Metrics — the only allowed way

```python
from eval import evaluate_forecast, evaluate_arrays
evaluate_forecast("outputs/gnn/metr-la/forecast.parquet", "metr-la", split="test")
```
CLI: `python -m eval.forecast_metrics --forecast <file> --dataset metr-la --out results/x.csv`.
Masked MAE / RMSE / MAPE (%) at 15/30/45/60 min (mask: true speed == 0), congestion F1 (p ≥ 0.5) and AUROC.
Inside training loops use `evaluate_arrays(y_true, y_pred)` on **unscaled** arrays `[S,12,N]`.
Log to MLflow with `tools.mlflow_utils.start_run` + `eval.forecast_metrics.log_to_mlflow`.
