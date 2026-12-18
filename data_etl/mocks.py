"""Mocks of ALL contract formats, so every part can start before real data exists.

    python -m data_etl.mocks --out data/mock

Produces
    data/mock/raw/mock-la.h5                  synthetic METR-LA-like .h5 (real LA sensor ids/graph)
    data/processed/mock-la/...                full processed dataset (X.npy, splits.json, ...)
    data/mock/forecast.parquet                Parts 3/4 output format
    data/mock/cv_obs.parquet                  Part 2 output format
    data/mock/camera_config.yaml              Part 2 camera config
    data/mock/annotated.mp4                   Part 2 annotated video (moving boxes)
    data/mock/rl_eval.csv                     Part 5 output format
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .benchmarks import SENSOR_GRAPH
from .benchmarks import run as run_benchmark_etl
from .dataset import data_root

CLASSES = ("car", "bus", "van", "others")


# ------------------------------------------------------------------ speed series
def synth_speed(index: pd.DatetimeIndex, n: int, seed=0, freeflow=(60, 70), missing=0.03):
    """Rush-hour dips, lighter weekends, AR(1) noise, random incidents, zeros = missing."""
    rng = np.random.default_rng(seed)
    T = len(index)
    h = np.asarray(index.hour + index.minute / 60)[:, None]
    wk = np.asarray(index.day_of_week < 5)[:, None]
    ff = rng.uniform(*freeflow, n)[None, :]
    am, pm = rng.uniform(0.1, 0.7, n)[None, :], rng.uniform(0.1, 0.7, n)[None, :]
    dip = am * np.exp(-((h - 8.0) ** 2) / 1.0) + pm * np.exp(-((h - 17.5) ** 2) / 1.6)
    dip = dip * np.where(wk, 1.0, 0.3)
    noise = np.zeros((T, n))
    e = rng.normal(0, 1.2, (T, n))
    for t in range(1, T):
        noise[t] = 0.9 * noise[t - 1] + e[t]
    speed = ff * (1 - dip) + noise
    for _ in range(max(1, T // 2000)):  # incidents: 30-90 min, 40-70% drop
        s, t0, dur = rng.integers(n), rng.integers(T - 20), rng.integers(6, 18)
        speed[t0 : t0 + dur, s] *= rng.uniform(0.3, 0.6)
    speed = np.clip(speed, 3, 80)
    speed[rng.random((T, n)) < missing] = 0.0
    for _ in range(max(1, n // 5)):  # sensor outage blocks
        s, t0 = rng.integers(n), rng.integers(T - 50)
        speed[t0 : t0 + rng.integers(12, 48), s] = 0.0
    return speed.astype(np.float32)


def make_mock_h5(path: Path, n_sensors=30, days=21, seed=0) -> Path:
    ids = (SENSOR_GRAPH / "graph_sensor_ids.txt").read_text().strip().split(",")[:n_sensors]
    index = pd.date_range("2012-03-01", periods=days * 288, freq="5min")
    df = pd.DataFrame(synth_speed(index, len(ids), seed), index=index, columns=ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_hdf(path, key="df", mode="w")
    return path


# ------------------------------------------------------------------ part outputs
def mock_forecast(ds_name: str, model="mock", seed=1) -> pd.DataFrame:
    from eval.forecast_io import arrays_to_frame
    from eval.forecast_metrics import get_targets, speed_to_pcong

    rng = np.random.default_rng(seed)
    y_true, _, issue, ds = get_targets(ds_name, "test", horizons=tuple(range(1, 13)))
    fill = np.asarray(ds.congestion["freeflow"])[None, None, :]
    base = np.where(y_true > 0, y_true, fill)
    sd = np.linspace(1.0, 4.0, 12)[None, :, None]
    y = base + rng.normal(0, 1, base.shape) * sd
    p = speed_to_pcong(y, ds.congestion["threshold"], ds.congestion["freeflow"])
    return arrays_to_frame(
        y,
        issue,
        ds.sensor_ids,
        model,
        ds.meta["name"],
        horizons_steps=tuple(range(1, 13)),
        p_congested=p,
        quantiles={"q10": y - 1.28 * sd, "q50": y, "q90": y + 1.28 * sd},
    )


def mock_camera_config(camera_id="cam01", edge_id="edge_0", sensor_id=None) -> dict:
    return {
        "camera_id": camera_id,
        "video": f"{camera_id}.mp4",
        "fps": 25,
        "image_size": [960, 540],
        "edge_id": edge_id,  # SUMO edge (Baku-Sim) the camera looks at
        "sensor_id": sensor_id or edge_id,  # column in X.npy fed by this camera
        "direction": "inbound",
        "rois": [
            {
                "lane_id": f"{edge_id}_0",
                "polygon": [[300, 540], [430, 200], [480, 200], [420, 540]],
                "length_m": 60.0,
            },
            {
                "lane_id": f"{edge_id}_1",
                "polygon": [[420, 540], [480, 200], [530, 200], [540, 540]],
                "length_m": 60.0,
            },
        ],
        # pixel -> metres on road plane (from 4 points, 3.5 m lane width)
        "homography": [[0.02, 0.0, -6.0], [0.0, 0.11, -22.0], [0.0, 0.0015, 1.0]],
        "class_names": list(CLASSES),
    }


def mock_cv_obs(start="2026-03-02 07:00", minutes=120, camera_id="cam01", edge_id="edge_0", seed=2):
    """cv_obs.parquet: one row per camera x lane x 60-s window (+ lane_id='all' aggregate)."""
    rng = np.random.default_rng(seed)
    w = pd.date_range(start, periods=minutes, freq="60s")
    rows = []
    for i, ws in enumerate(w):
        load = 0.5 + 0.5 * np.sin(np.pi * i / minutes)
        for lane in (0, 1):
            c = rng.poisson([14 * load, 1 * load, 3 * load, 1 * load])
            # vehicles inside a 60 m ROI at a time ~ count/min * ~6 s dwell / 60 s
            dens = c.sum() * rng.uniform(5, 8) / 60 / 0.060
            spd = max(5.0, 60 - 0.9 * dens + rng.normal(0, 3))
            rows.append(
                {
                    "window_start": ws,
                    "window_end": ws + pd.Timedelta("60s"),
                    "camera_id": camera_id,
                    "edge_id": edge_id,
                    "lane_id": f"{edge_id}_{lane}",
                    **{f"count_{k}": int(v) for k, v in zip(CLASSES, c, strict=True)},
                    "count_total": int(c.sum()),
                    "density_veh_km": float(dens),
                    "speed_kmh": float(spd),
                    "n_tracks": int(c.sum()),
                    "occupancy": float(min(100.0, dens / 1.5)),
                }
            )
    df = pd.DataFrame(rows)
    agg = (
        df.groupby(["window_start", "window_end", "camera_id", "edge_id"], as_index=False)
        .agg(
            **{f"count_{k}": (f"count_{k}", "sum") for k in CLASSES},
            count_total=("count_total", "sum"),
            density_veh_km=("density_veh_km", "mean"),
            speed_kmh=("speed_kmh", "mean"),
            n_tracks=("n_tracks", "sum"),
            occupancy=("occupancy", "mean"),
        )
        .assign(lane_id="all")
    )
    return pd.concat([df, agg], ignore_index=True)


def mock_rl_eval(seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = {"normal": 42.0, "peak": 78.0, "incident": 95.0}
    factor = {
        "fixed_webster": 1.0,
        "actuated": 0.88,
        "max_pressure": 0.82,
        "dqn": 0.84,
        "ppo": 0.79,
        "ppo_forecast": 0.76,
    }
    rows = []
    for sc, b in base.items():
        for ctrl, f in factor.items():
            for s in range(5):
                wait = b * f * rng.uniform(0.95, 1.05)
                rows.append(
                    {
                        "scenario": sc,
                        "controller": ctrl,
                        "seed": s,
                        "avg_wait_s": round(wait, 2),
                        "avg_queue_veh": round(wait / 6, 2),
                        "avg_travel_time_s": round(180 + 2.2 * wait, 1),
                        "throughput_veh": int(3600 * rng.uniform(0.9, 1.0) * (1.1 - 0.1 * f)),
                        "episode_sim_s": 3600,
                    }
                )
    return pd.DataFrame(rows)


def mock_video(path: Path, cam_cfg: dict, seconds=8, fps=12):
    import cv2

    w, h = cam_cfg["image_size"]
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(0)
    cars = [[rng.uniform(330, 520), rng.uniform(200, 540), rng.uniform(4, 9)] for _ in range(9)]
    for f in range(seconds * fps):
        img = np.full((h, w, 3), (60, 60, 60), np.uint8)
        for roi in cam_cfg["rois"]:
            cv2.polylines(img, [np.array(roi["polygon"], np.int32)], True, (0, 200, 255), 2)
        n_in = 0
        for c in cars:
            c[1] -= c[2]
            if c[1] < 180:
                c[1] = 540
            s = 0.4 + 0.6 * (c[1] - 180) / 360
            x0, y0 = int(c[0] - 25 * s), int(c[1] - 18 * s)
            cv2.rectangle(img, (x0, y0), (int(c[0] + 25 * s), int(c[1] + 18 * s)), (0, 255, 0), 2)
            cv2.putText(img, "car", (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            n_in += 1
        cv2.putText(
            img,
            f"MOCK  count={n_in}  t={f / fps:.1f}s",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        vw.write(img)
    vw.release()
    return path


def build_all(out: Path, n_sensors=30, days=21) -> dict:
    out = Path(out)
    h5 = make_mock_h5(out / "raw" / "mock-la.h5", n_sensors, days)
    ds_dir = run_benchmark_etl("metr-la", h5, data_root() / "mock-la", name="mock-la")

    fc = mock_forecast("mock-la")
    fc.to_parquet(out / "forecast.parquet", index=False)
    cfg = mock_camera_config()
    (out / "camera_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    mock_cv_obs().to_parquet(out / "cv_obs.parquet", index=False)
    mock_rl_eval().to_csv(out / "rl_eval.csv", index=False)
    try:
        mock_video(out / "annotated.mp4", cfg)
    except ImportError:
        print("opencv not installed -> skipping mock video")
    return {"dataset": ds_dir, "out": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mock")
    ap.add_argument("--sensors", type=int, default=30)
    ap.add_argument("--days", type=int, default=21)
    a = ap.parse_args()
    r = build_all(Path(a.out), a.sensors, a.days)
    print("mocks written:", r)


if __name__ == "__main__":
    main()
