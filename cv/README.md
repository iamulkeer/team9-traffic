# Part 2 — Computer Vision

Camera video → **YOLO26** detection → **ByteTrack / BoT-SORT** tracking → per-lane counts, density,
speed, occupancy in 60-s windows → `cv_obs.parquet` + annotated video (contract v1, sections 3–5).

| file | what |
|---|---|
| `detrac.py` | UA-DETRAC → YOLO dataset (split by sequence, ignored regions masked) + MOT ground truth |
| `train.py` | YOLO26n / YOLO26s training; follows `slurm/train_template.sh` (`--ckpt-dir`, `--resume`) |
| `infer.py` | `infer_video()` — what `pipeline/run_demo.py` calls; also a CLI |
| `counting.py` | tracks → 60-s window rows (pure, unit-tested) |
| `geometry.py`, `calibrate.py` | homography pixel → metres, lane ROIs, `camera_config.yaml` maker |
| `mot_metrics.py`, `eval_tracking.py` | MOTA / IDF1 / ID switches: detector × tracker comparison |
| `trackers/*.yaml` | ByteTrack and BoT-SORT tuned for fixed 25 fps traffic cameras |
| `configs/cv_yolo26{n,s}.yaml` | training recipes (same recipe, so n vs s is a fair comparison) |

Tests: `pytest tests/test_cv.py`. They need no weights, GPU or data (synthetic tracks with known truth).

## What `cv_obs.parquet` means (for Part 1)

One row per camera × lane × 60-s window, plus `lane_id = "all"`. Definitions match the Baku-Sim
E2 detectors (`baku_sim/network.py`, `convert.py`), so CV can overwrite those channels directly:

| column | definition |
|---|---|
| `count_<class>`, `count_total` | vehicles that **entered** the lane ROI in the window (seen ≥ 3 frames in it). `all` counts each track once, even after a lane change. Flow veh/h = count × 60 |
| `speed_kmh` | vehicle-time weighted mean speed inside the ROI (road-plane displacement over 1 s, median-smoothed). **Empty road → `free_flow_kmh`** (the lane speed limit, as Baku-Sim reports it; filled from the SUMO net by `calibrate --net`, default 50), never NaN |
| `density_veh_km` | mean vehicles in the ROI / ROI length, per lane; `all` = mean over lanes |
| `occupancy` | **percent 0–100** of ROI length covered by vehicles (class length priors), E2-style; `all` = mean over lanes |
| `n_tracks` | distinct tracks inside the ROI in the window |
| `window_end` | `window_start + 60 s`, except the last window of a video, which ends at the last frame |

⚠ **For Part 1:** `data_etl/mocks.py` writes `occupancy` as a 0–1 fraction, but the Baku-Sim channel
it is merged into is in %. Part 2 writes %, so the mock should be changed to `min(100, dens / 1.5)`.

Extra outputs per camera in `<out_dir>/<camera_id>/`: `tracks.parquet` (every box: frame, track id,
class, lane, road position in metres, speed) and `summary.json`.

## Runbook on the GPU server

All in the JupyterLab terminal, from the repo root `/data/teams/team9/code`, team venv active.
`TEAM=/data/teams/team9`.

### 0. Once: packages and weights

```bash
pip install -e ".[cv]"          # ultralytics (YOLO26) + lap. torch cu128 is already in the team env
# jobs may have no internet: fetch weights and the plot font now, in the repo root
python -c "from ultralytics import YOLO; YOLO('yolo26n.pt'); YOLO('yolo26s.pt'); \
from ultralytics.utils.checks import check_font; check_font('Arial.ttf')"
```
If ultralytics pulled in a torch other than cu128 (`pip show torch`), reinstall it with Part 1's
`bash tools/setup_env.sh`. If `import cv2` fails with `libGL.so.1`, run
`pip uninstall -y opencv-python && pip install opencv-python-headless`.

### 1. UA-DETRAC → YOLO (CPU job, ~10–20 min)

Get the UA-DETRAC train and test images plus the XML annotations (official site or a mirror) and
extract them under `$TEAM/data/raw/ua-detrac/`. The exact layout does not matter: the converter
searches for `MVI_xxxxx/` frame folders and `MVI_xxxxx*.xml` files.

```bash
sbatch --job-name=cv_detrac slurm/cpu_template.sh \
    python -m cv.detrac prepare --root $TEAM/data/raw/ua-detrac --out $TEAM/data/detrac_yolo --jobs 8
cat $TEAM/data/detrac_yolo/stats.json | head -30     # images / boxes per split
```
Train = 50 train sequences every 5th frame (~16k images); val = 10 held-out **sequences** (every
6th) every 10th frame; test = the 40 official test sequences. About 3 GB.

### 2. Smoke test on the debug slice (< 30 min, 1g.20gb)

```bash
srun --gres=gpu:1g.20gb:1 --time=00:25:00 --cpus-per-task=8 --mem=32G \
    python -m cv.train --config configs/cv_yolo26n.yaml --epochs 2 --fraction 0.05 \
    --ckpt-dir $TEAM/checkpoints/cv_smoke --no-eval
```
From the log, note **GPU_mem** and **seconds per epoch**, then set `--time` below from them.
Full epoch on the fast slice ≈ smoke epoch time × 20 (all the data) ÷ 2 (twice the compute).
Delete `$TEAM/checkpoints/cv_smoke` afterwards.

### 3. Train (fast slice, one team job at a time: book the sheet, tell the team)

```bash
sbatch --job-name=cv_yolo26n --time=04:00:00 --cpus-per-task=8 --mem=32G \
    slurm/train_template.sh python -m cv.train --config configs/cv_yolo26n.yaml
# after it finishes:
sbatch --job-name=cv_yolo26s --time=07:00:00 --cpus-per-task=8 --mem=32G \
    slurm/train_template.sh python -m cv.train --config configs/cv_yolo26s.yaml
```
The job name sets the checkpoint folder `$TEAM/checkpoints/<job-name>/`. If the time runs out, the
template resubmits and training resumes from `last.pt`. At the end you get `best.pt` and
`metrics.json` (val + test mAP50 / mAP50-95 per class, ms per image), logged to MLflow `part2-cv`.

### 4. Tracking: ByteTrack vs BoT-SORT × YOLO26n vs YOLO26s

```bash
sbatch --job-name=cv_track_eval --gres=gpu:2g.20gb:1 --time=02:00:00 --cpus-per-task=8 --mem=32G \
    --output=logs/%x-%j.out --wrap "python -m cv.eval_tracking --mot $TEAM/data/detrac_yolo/mot/val \
    --weights $TEAM/checkpoints/cv_yolo26n/best.pt $TEAM/checkpoints/cv_yolo26s/best.pt \
    --trackers bytetrack botsort --out $TEAM/outputs/cv/tracking"
```
→ `summary.md`: MOTA, IDF1, ID switches, MT/ML, FPS. Pick the detector and tracker for the demo from it.
Rerun with `--mot .../mot/test` once for the final report numbers.

### 5. Camera video → cv_obs.parquet + annotated video

```bash
python -m cv.calibrate snapshot --video data/videos/cam01.mp4 --out cam01_grid.png  # read 4 corners
python -m cv.calibrate make --video data/videos/cam01.mp4 --camera-id cam01 --edge-id <SUMO edge> \
    --pixels "x,y;x,y;x,y;x,y" --length-m 60 --net sim/baku.net.xml --facing toward \
    --start-time "2026-03-02 07:00" \
    --out configs/cameras/cam01.yaml        # open configs/cameras/cam01.png: ROIs must sit on the lanes
srun --gres=gpu:2g.20gb:1 --time=00:20:00 python -m cv.infer --video data/videos/cam01.mp4 \
    --camera-config configs/cameras/cam01.yaml --out $TEAM/outputs/cv --tracker bytetrack
```
`--net` reads the lane count, the SUMO lane ids (`--facing toward` = camera sees headlights, `away` =
rear lights; SUMO lane `_0` is the rightmost driving lane) and the speed limit from the network, and warns
if the edge is not a Baku-Sim sensor. The edge must be one of the 22 sensor edges, the incoming edges of the
8 traffic lights, for example `1415063191#1` (28 May küçəsi, 4 lanes, 100 km/h) or `179233991#1`
(Azadlıq prospekti, 3 lanes). Baku-Sim's E2 detector covers the last ≤150 m before the stop line, so
put the ROI near the stop line too.
No Baku footage yet? Use a UA-DETRAC test sequence:
`python -m cv.detrac video --seq-dir <.../MVI_40701> --out data/videos/cam01.mp4`.
`infer_video` uses, in order: `--weights`, `weights:` in the camera config, `$TEAM9_CV_WEIGHTS`,
`$TEAM/checkpoints/cv_yolo26s/best.pt`, `.../cv_yolo26n/best.pt`, and finally COCO `yolo26n.pt`
(car/bus/truck/motorcycle mapped to our classes).

**Hand-off to Part 1:** in `configs/demo.yaml`, set the camera `config:` to `configs/cameras/cam01.yaml`
and `video:` to the clip. The pipeline then calls `cv.infer_video` and the manifest says `source: part2`.
The `edge_id` must be a Baku-Sim sensor (`graph.npz` `sensor_ids`); otherwise the pipeline attaches
the camera to the busiest road.

## GPU budget (Part 2 share: 34 h)

| step | slice | estimate |
|---|---|---|
| smoke tests | debug 1g.20gb | 2 × 25 min |
| YOLO26n, 40 epochs @ 960 | fast | 2–4 h |
| YOLO26s, 40 epochs @ 960 | fast | 4–7 h |
| tracking eval (2 detectors × 2 trackers, val + test) | fast | ~2 h |
| demo inference, re-runs | fast | ~1 h |
| **total** | | **~9–14 h**, the rest is reserve (e.g. YOLO26s at 1280 or a re-run) |

These are estimates; replace them with the epoch time measured in step 2. `patience: 10` stops early
once val mAP stops improving.

## Design notes

* **Split by sequence**, never by frame: consecutive UA-DETRAC frames are near-duplicates, so a frame
  split leaks and inflates val mAP. For the same reason training keeps only every 5th frame.
* **Ignored regions** (unlabelled parked or far vehicles) are painted grey, so correct detections there
  are not trained as background. Predictions there are also excluded from MOT metrics.
* **imgsz 960** = native UA-DETRAC width; 640 shrinks far vehicles below what the detector can resolve.
* Our own MOT metric code, because py-motmetrics fails on numpy 2. Unit-tested against hand-computed cases.
* BoT-SORT uses `gmc_method: none` (static cameras) and ReID from the detector's own features (`model: auto`).
