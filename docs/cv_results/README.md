# Part 2 results: computer vision

These are the Part 2 results, copied from the team9 GPU server on 2026-12-18. The large files stay on the server, which is not backed up: the weights are in `/data/teams/team9/checkpoints/cv_yolo26{n,s}/` and the annotated video is `/data/teams/team9/outputs/cv/cam01/cam01/annotated.mp4` (50 MB).

## Dataset: UA-DETRAC (the official release from Google Drive, with XML annotations)

| split | sequences | images | boxes (car / van / bus / others) |
|---|---|---|---|
| train | 50 | 13,440 | 83,264 / 9,229 / 6,130 / 589 |
| val (held-out train sequences) | 10 | 1,501 | 10,557 / 1,315 / 335 / 92 |
| test (official test set) | 40 | 5,625 | 55,557 / 3,891 / 7,252 / 1,701 |

The full per-sequence breakdown is in `dataset_stats.json`.

## Detector: YOLO26n

| | value |
|---|---|
| model | YOLO26n, COCO-pretrained, fine-tuned at 960 px, batch 32, AMP |
| training | 20 of 40 epochs. Training stopped early after no improvement for 10 epochs; the best epoch was 10. It took 0.80 h on one `2g.20gb` MIG slice. |
| GPU memory | 11.5–12.1 GB |
| speed | 2.7 ms per image on the GPU slice (val pass in the training log); about 50 ms per image on 8 EPYC CPU cores |

| split | mAP50 | mAP50-95 | precision | recall | mAP50-95 per class: car / bus / van / others |
|---|---|---|---|---|---|
| val | **0.776** | **0.602** | 0.810 | 0.724 | 0.699 / 0.807 / 0.574 / 0.329 |
| test | **0.533** | **0.379** | 0.586 | 0.500 | 0.580 / 0.473 / 0.367 / 0.096 |

The test set has different sites, night and rain scenes, and the rare "others" class, so test scores are much lower than val scores; this is the usual UA-DETRAC pattern. For comparison, a smoke-test run of 2 epochs on 5% of the training data reached val mAP50 = 0.296. The per-epoch curve is in `yolo26n/results.csv` and the training settings are in `yolo26n/args.yaml`.

`yolo26n/metrics.json` was written by the `--eval-only` re-run on the CPU, so its `"device": "cpu"` and `speed_ms` describe that evaluation, not the training.

## Detector: YOLO26s

YOLO26s uses the same recipe as YOLO26n except batch 16. Training stopped early after 28 epochs; the best epoch was 18. It took 1.87 h on the `2g.20gb` slice and used about 11 GB of GPU memory. It has 9.5 M parameters and 20.8 GFLOPs, against 2.4 M and 5.4 GFLOPs for YOLO26n.

| split | mAP50 | mAP50-95 | precision | recall |
|---|---|---|---|---|
| val | **0.805** | **0.625** | 0.875 | 0.741 |
| test | **0.624** | **0.456** | 0.666 | 0.622 |

## YOLO26n vs YOLO26s

| | params | val mAP50-95 | test mAP50 | test mAP50-95 | CPU ms/img (8 cores) | training time |
|---|---|---|---|---|---|---|
| YOLO26n | 2.4 M | 0.602 | 0.533 | 0.379 | ~50 | 0.80 h |
| YOLO26s | 9.5 M | 0.625 | **0.624** | **0.456** | ~145 | 1.87 h |

YOLO26s gains about 9 points of mAP50 on the official test set, which has unseen sites, night and rain, but it is about 3× slower on the CPU. Both models run far faster than real time on the GPU slice; tracking runs at 63–69 fps (table below).

## Tracking: ByteTrack vs BoT-SORT (UA-DETRAC val, 10 sequences, 1,225 ground-truth vehicles)

| detector | tracker | MOTA | IDF1 | MOTP | ID switches | FP | FN | recall | precision | fps |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO26n | ByteTrack | 65.0 | 82.5 | 85.1 | 255 | 26,214 | 15,037 | 87.3 | 79.8 | 64.2 |
| YOLO26n | BoT-SORT | 72.9 | 86.3 | 87.4 | 245 | 22,836 | 9,076 | 92.4 | 82.8 | 64.2 |
| YOLO26s | ByteTrack | 66.9 | 83.3 | 85.3 | 163 | 22,754 | 16,399 | 86.2 | 81.8 | 68.6 |
| **YOLO26s** | **BoT-SORT** | **75.9** | **87.8** | **87.7** | **120** | 18,359 | 10,182 | 91.4 | **85.5** | 63.0 |

**Best: YOLO26s + BoT-SORT.** It has the highest MOTA and IDF1 and half the ID switches of YOLO26n + ByteTrack. BoT-SORT beats ByteTrack with both detectors, by about 8–9 MOTA points: its camera-motion compensation and re-matching keep vehicles in the queue on one id. The fps above is measured on the `2g.20gb` slice, so the choice does not cost real-time speed there.

The demo `cv_obs.parquet` above was made with YOLO26n + ByteTrack, the first pair that finished. For the final system, use **YOLO26s + BoT-SORT**:
`python -m cv.infer ... --weights $TEAM/checkpoints/cv_yolo26s/best.pt --tracker botsort`.

The MOT ground truth is the official UA-DETRAC XML tracks. Ignored regions are removed before matching, and matching uses IoU ≥ 0.5 (`cv/mot_metrics.py`).

## Tracking and traffic measurements: `cv_obs.parquet`

The demo camera `cam01` is UA-DETRAC test sequence MVI_40701, 45 s long (1,130 frames at 25 fps). It shows a queue at a signalised approach. There is no real Baku footage yet, so the clip stands in for a camera on **Azadlıq prospekti, SUMO edge `179233991#1`**: 3 lanes, 100 km/h, a Baku-Sim sensor edge in `sim/baku.net.xml`. The calibration is in `configs/cam01.yaml`, with a 20 m region of interest per lane.

The pipeline is YOLO26n `best.pt` plus ByteTrack, run on the CPU at 11.75 fps.

| lane | car | bus | van | others | total | density (veh/km) | speed (km/h) | occupancy (%) |
|---|---|---|---|---|---|---|---|---|
| `179233991#1_2` | 22 | 1 | 6 | 1 | 30 | 45.1 | 16.1 | 21.6 |
| `179233991#1_1` | 21 | 5 | 3 | 1 | 30 | 36.1 | 15.1 | 20.6 |
| `179233991#1_0` | 21 | 7 | 3 | 0 | 31 | 44.8 | 10.6 | 34.0 |
| all | 32 | 7 | 9 | 0 | 48 | 42.0 | 13.9 | 25.4 |

The clip is shorter than one aggregation window, so the table has one window. A track is counted in every lane where its ground point is seen: when it changes lane, turns across the region of interest, or sits on a lane line. The "all" row counts each vehicle once (`cv/counting.py`), so the per-lane totals add up to more than 48. The speeds are low because the cars are queuing at a red light.

`annotated_frame1.jpg` and `annotated_frame2.jpg` are frames from the annotated video. They show the boxes with class, track id and speed, the lane regions, and the live counters.

## Reproduce

```
bash slurm/cv_part2.sh setup | download | check-data | prepare | smoke | train-n | train-s | track-eval | demo-video
python -m cv.infer --video data/videos/cam01.mp4 --camera-config configs/cam01.yaml \
    --weights $TEAM/checkpoints/cv_yolo26n/best.pt --tracker bytetrack --out outputs/cv/cam01
```
