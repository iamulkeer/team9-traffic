"""Write any traffic dataset (benchmark or Baku-Sim) in the shared team9 format."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .graph import gaussian_adjacency

SPLIT_RATIOS = (0.7, 0.1, 0.2)
CONGESTION_RATIO = 0.6  # congested if speed < 0.6 * free-flow speed
FREEFLOW_PCT = 85  # free-flow speed = 85th percentile of observed train speeds


def chrono_splits(T: int, ratios=SPLIT_RATIOS) -> dict:
    a = int(round(T * ratios[0]))
    b = int(round(T * (ratios[0] + ratios[1])))
    return {"train": [0, a], "val": [a, b], "test": [b, T], "ratios": list(ratios)}


def congestion_labels(
    speed: np.ndarray,
    train_end: int,
    ratio: float = CONGESTION_RATIO,
    freeflow_mask=None,
    occupancy=None,
    min_occupancy: float | None = None,
):
    """speed [T,N] with 0 = missing -> labels int8 [T,N] (1/0/-1), free-flow [N], thr [N].

    freeflow_mask [T,N] (optional): which cells may be used to estimate free-flow speed
    (Baku-Sim: only intervals with vehicles on the detector, not the filled speed limit).
    occupancy + min_occupancy (optional): congested only if also occupancy >= min_occupancy
    (Baku-Sim: a lone car stopped at a red light at night is not congestion).
    """
    tr = speed[:train_end].astype(np.float64)
    ok = tr > 0
    if freeflow_mask is not None:
        ok &= np.asarray(freeflow_mask[:train_end], bool)
    tr = np.where(ok, tr, np.nan)
    ff = np.nanpercentile(tr, FREEFLOW_PCT, axis=0)
    glob = np.nanmedian(ff) if np.isfinite(ff).any() else 1.0
    ff = np.where(np.isfinite(ff), ff, glob)
    thr = ratio * ff
    slow = speed < thr[None, :]
    if occupancy is not None and min_occupancy is not None:
        slow &= occupancy >= min_occupancy
    labels = np.where(speed > 0, slow.astype(np.int8), np.int8(-1))
    return labels.astype(np.int8), ff.astype(np.float32), thr.astype(np.float32)


def time_features(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    tod = np.asarray(index.hour * 60 + index.minute) / 1440.0
    dow = np.asarray(index.day_of_week) / 7.0
    return {"tod": tod.astype(np.float32), "dow": dow.astype(np.float32)}


def write_dataset(
    out_dir: str | Path,
    name: str,
    features: dict[str, pd.DataFrame],
    dist: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    speed_unit: str,
    adj: np.ndarray | None = None,
    adj_threshold: float = 0.1,
    extra_graph: dict | None = None,
    extra_meta: dict | None = None,
    add_time_features: bool = True,
    freeflow_mask: np.ndarray | None = None,
    congestion_min_occupancy: float | None = None,
) -> Path:
    """features: ordered dict name -> wide DataFrame [T x N] (DatetimeIndex, sensor columns).

    The first feature MUST be 'speed' (0.0 = missing). Others (flow, occupancy) are optional.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = list(features)
    assert names[0] == "speed", "first feature must be speed"
    speed_df = features["speed"]
    index = pd.DatetimeIndex(speed_df.index)
    step = pd.Series(index[:100]).diff().dropna()
    freq_min = int(step.mode().iloc[0].total_seconds() // 60) if len(step) else 5
    sensor_ids = [str(c) for c in speed_df.columns]
    T, N = speed_df.shape

    chans = []
    for k in names:
        df = features[k]
        assert df.shape == (T, N), f"{k}: shape {df.shape} != {(T, N)}"
        chans.append(np.nan_to_num(df.to_numpy(dtype=np.float32), nan=0.0))
    if add_time_features:
        tf = time_features(index)
        for k in ("tod", "dow"):
            chans.append(np.repeat(tf[k][:, None], N, axis=1))
            names.append(k)
    X = np.stack(chans, axis=-1).astype(np.float32)  # [T,N,F]

    splits = chrono_splits(T)
    occ = X[..., names.index("occupancy")] if "occupancy" in names else None
    labels, ff, thr = congestion_labels(
        X[..., 0],
        splits["train"][1],
        freeflow_mask=freeflow_mask,
        occupancy=occ,
        min_occupancy=congestion_min_occupancy,
    )

    # scaler from train only; speed ignores zeros (missing)
    tr = X[: splits["train"][1]]
    scaler = {"feature_names": names, "mean": [], "std": []}
    for i, k in enumerate(names):
        v = tr[..., i].astype(np.float64)
        if k == "speed":
            v = v[v > 0]
        mu, sd = float(v.mean()), float(v.std())
        scaler["mean"].append(mu)
        scaler["std"].append(sd if sd > 1e-8 else 1.0)

    if adj is None:
        adj = gaussian_adjacency(dist, adj_threshold)

    np.save(out / "X.npy", X)
    np.save(out / "labels.npy", labels)
    np.savez_compressed(
        out / "graph.npz",
        sensor_ids=np.array(sensor_ids),
        adj=adj.astype(np.float32),
        dist=dist.astype(np.float32),
        lat=np.asarray(lat, dtype=np.float64),
        lon=np.asarray(lon, dtype=np.float64),
        **(extra_graph or {}),
    )
    (out / "splits.json").write_text(json.dumps(splits, indent=2))
    (out / "scaler.json").write_text(json.dumps(scaler, indent=2))
    (out / "congestion.json").write_text(
        json.dumps(
            {
                "rule": f"congested if speed < {CONGESTION_RATIO} * freeflow; freeflow = p{FREEFLOW_PCT} of train speeds"
                + (
                    f"; and occupancy >= {congestion_min_occupancy}%"
                    if congestion_min_occupancy
                    else ""
                ),
                "min_occupancy": congestion_min_occupancy,
                "ratio": CONGESTION_RATIO,
                "freeflow": ff.round(3).tolist(),
                "threshold": thr.round(3).tolist(),
                "positive_rate_train": float((labels[: splits["train"][1]] == 1).mean()),
            },
            indent=2,
        )
    )
    meta = {
        "name": name,
        "T": int(T),
        "N": int(N),
        "F": int(X.shape[-1]),
        "feature_names": names,
        "freq_min": freq_min,
        "start": str(index[0]),
        "end": str(index[-1]),
        "speed_unit": speed_unit,
        "missing_value": 0.0,
        "split_times": {
            k: [str(index[v[0]]), str(index[v[1] - 1])] for k, v in splits.items() if k != "ratios"
        },
        "contract_version": "v1",
    }
    meta.update(extra_meta or {})
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # long table (handy for pandas / dashboard)
    long = pd.DataFrame(
        {
            "timestamp": np.repeat(index.values, N),
            "sensor_id": pd.Categorical.from_codes(np.tile(np.arange(N), T), sensor_ids),
        }
    )
    for i, k in enumerate(names):
        if k in ("tod", "dow"):
            continue
        long[k] = X[..., i].reshape(-1)
    long["congested"] = labels.reshape(-1)
    long.to_parquet(out / "series.parquet", index=False)
    return out
