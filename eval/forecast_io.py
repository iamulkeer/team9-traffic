"""forecast.parquet (contract v1) <-> numpy arrays.

forecast.parquet columns
    dataset      str     metr-la | pems-bay | baku-sim
    split        str     val | test
    model        str     ha | sarima | lightgbm | lstm | gru | transformer | patchtst | stgcn | gwnet | dcrnn
    issue_time   ts      timestamp of the LAST observed input step
    target_time  ts      issue_time + horizon_min
    horizon_min  int16   5..60 (15/30/45/60 are required, the rest optional)
    sensor_id    str
    y_pred       float32 predicted speed (dataset units)
    p_congested  float32 probability of congestion at target_time (NaN if the model has none)
    q10,q50,q90  float32 optional quantiles
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = [
    "dataset",
    "split",
    "model",
    "issue_time",
    "target_time",
    "horizon_min",
    "sensor_id",
    "y_pred",
]
OPTIONAL = ["p_congested", "q10", "q50", "q90"]


def arrays_to_frame(
    y_pred: np.ndarray,
    issue_times,
    sensor_ids,
    model: str,
    dataset: str,
    split: str = "test",
    horizons_steps=(3, 6, 9, 12),
    step_min: int = 5,
    p_congested: np.ndarray | None = None,
    quantiles: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """y_pred [S, H, N] with H = 12 (all steps) or H = len(horizons_steps)."""
    y_pred = np.asarray(y_pred)
    S, H, N = y_pred.shape
    steps = list(range(1, 13)) if H == 12 else list(horizons_steps)
    assert len(steps) == H, f"H={H} does not match horizons {steps}"
    keep = [i for i, s in enumerate(steps) if s in horizons_steps]
    steps_k = np.array([steps[i] for i in keep])
    issue = pd.DatetimeIndex(issue_times).values

    def flat(a):
        return np.asarray(a)[:, keep, :].reshape(-1).astype(np.float32)

    K = len(keep)
    df = pd.DataFrame(
        {
            "dataset": dataset,
            "split": split,
            "model": model,
            "issue_time": np.repeat(issue, K * N),
            "horizon_min": np.tile(np.repeat(steps_k * step_min, N), S).astype(np.int16),
            "sensor_id": np.tile(np.asarray(sensor_ids).astype(str), S * K),
            "y_pred": flat(y_pred),
        }
    )
    df["target_time"] = df["issue_time"] + pd.to_timedelta(df["horizon_min"], unit="min")
    df["p_congested"] = flat(p_congested) if p_congested is not None else np.float32(np.nan)
    for q, arr in (quantiles or {}).items():
        df[q] = flat(arr)
    return df[[c for c in REQUIRED + OPTIONAL if c in df.columns]]


def frame_to_arrays(df: pd.DataFrame, issue_times, sensor_ids, horizons_min=(15, 30, 45, 60)):
    """Back to dense arrays [S, len(horizons), N] for y_pred and p_congested (NaN if absent)."""
    issue_times = pd.DatetimeIndex(issue_times)
    s_idx = pd.Series(np.arange(len(issue_times)), index=issue_times)
    n_idx = pd.Series(np.arange(len(sensor_ids)), index=np.asarray(sensor_ids).astype(str))
    h_idx = pd.Series(np.arange(len(horizons_min)), index=list(horizons_min))
    d = df[df["horizon_min"].isin(horizons_min)]
    s = s_idx.reindex(pd.DatetimeIndex(d["issue_time"])).to_numpy()
    n = n_idx.reindex(d["sensor_id"].astype(str)).to_numpy()
    h = h_idx.reindex(d["horizon_min"]).to_numpy()
    ok = ~(np.isnan(s) | np.isnan(n) | np.isnan(h))
    s, n, h = s[ok].astype(int), n[ok].astype(int), h[ok].astype(int)
    shape = (len(issue_times), len(horizons_min), len(sensor_ids))
    y = np.full(shape, np.nan, dtype=np.float32)
    p = np.full(shape, np.nan, dtype=np.float32)
    y[s, h, n] = d["y_pred"].to_numpy()[ok]
    if "p_congested" in d:
        p[s, h, n] = d["p_congested"].to_numpy()[ok]
    return y, p


def write_forecast(df: pd.DataFrame, path: str | Path) -> Path:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"forecast frame misses required columns {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_forecast(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing} (contract v1)")
    return df
