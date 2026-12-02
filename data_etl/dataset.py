"""Shared reader for the team9 processed dataset format (contracts v1).

Every processed dataset lives in one folder:

    <root>/<name>/
        series.parquet   long table: timestamp, sensor_id, speed, [flow, occupancy], congested
        X.npy            float32 [T, N, F]; channel 0 = speed, 0.0 = missing
        labels.npy       int8   [T, N]; 1 congested, 0 free, -1 unknown (speed missing)
        graph.npz        sensor_ids, adj [N,N], dist [N,N] (m), lat, lon
        splits.json      chronological 70/10/20 on time index (half-open ranges)
        scaler.json      per-feature mean/std from TRAIN only (speed: zeros ignored)
        congestion.json  per-sensor free-flow speed and congestion threshold
        meta.json        feature names, units, freq, start/end, T, N

A forecast *sample* is identified by its origin index ``t``:
    input  = X[t - in_len : t]      (last observed step is t-1 -> "issue_time")
    target = X[t : t + out_len]     (step k = 1..12 is k*5 minutes ahead)
A sample belongs to a split if its whole target window lies inside the split.
Inputs may reach back into the previous split (no target leakage).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

IN_LEN = 12
OUT_LEN = 12
FREQ_MIN = 5


def data_root() -> Path:
    """Root folder with processed datasets (env TEAM9_DATA, default ./data)."""
    return Path(os.environ.get("TEAM9_DATA", "data")) / "processed"


def resolve(dataset: str | os.PathLike) -> Path:
    p = Path(dataset)
    if p.exists():
        return p
    return data_root() / str(dataset)


@dataclass
class TrafficDataset:
    path: Path
    X: np.ndarray
    labels: np.ndarray
    timestamps: pd.DatetimeIndex
    sensor_ids: np.ndarray
    adj: np.ndarray
    dist: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    splits: dict
    scaler: dict
    congestion: dict
    meta: dict
    extra_graph: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return self.X.shape[0]

    @property
    def N(self) -> int:
        return self.X.shape[1]

    @property
    def feature_names(self) -> list[str]:
        return self.meta["feature_names"]

    def origins(self, split: str, in_len: int = IN_LEN, out_len: int = OUT_LEN) -> np.ndarray:
        return window_origins(self.splits, split, in_len, out_len)

    def windows(self, split: str, in_len: int = IN_LEN, out_len: int = OUT_LEN):
        """Materialise (x [S,in,N,F], y [S,out,N], origins). Fine for METR-LA size."""
        t = self.origins(split, in_len, out_len)
        x = np.stack([self.X[i - in_len : i] for i in t]) if len(t) else np.empty((0,))
        y = np.stack([self.X[i : i + out_len, :, 0] for i in t]) if len(t) else np.empty((0,))
        return x, y, t

    def issue_times(self, origins: np.ndarray) -> pd.DatetimeIndex:
        return self.timestamps[np.asarray(origins) - 1]


def window_origins(splits: dict, split: str, in_len: int = IN_LEN, out_len: int = OUT_LEN):
    start, end = splits[split]
    lo = max(start, in_len)
    hi = end - out_len  # inclusive
    if hi < lo:
        return np.empty(0, dtype=np.int64)
    return np.arange(lo, hi + 1, dtype=np.int64)


def load(dataset: str | os.PathLike, mmap: bool = True) -> TrafficDataset:
    p = resolve(dataset)
    if not (p / "X.npy").exists():
        raise FileNotFoundError(f"No processed dataset at {p} (run data_etl first)")
    meta = json.loads((p / "meta.json").read_text())
    X = np.load(p / "X.npy", mmap_mode="r" if mmap else None)
    labels = np.load(p / "labels.npy", mmap_mode="r" if mmap else None)
    g = np.load(p / "graph.npz", allow_pickle=False)
    base = {"sensor_ids", "adj", "dist", "lat", "lon"}
    ts = pd.date_range(meta["start"], periods=meta["T"], freq=f"{meta['freq_min']}min")
    return TrafficDataset(
        path=p,
        X=X,
        labels=labels,
        timestamps=ts,
        sensor_ids=g["sensor_ids"].astype(str),
        adj=g["adj"],
        dist=g["dist"],
        lat=g["lat"],
        lon=g["lon"],
        splits=json.loads((p / "splits.json").read_text()),
        scaler=json.loads((p / "scaler.json").read_text()),
        congestion=json.loads((p / "congestion.json").read_text()),
        meta=meta,
        extra_graph={k: g[k] for k in g.files if k not in base},
    )
