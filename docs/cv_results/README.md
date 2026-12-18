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

Training is running on the server (job 233). Its results will be added here.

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
