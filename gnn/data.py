"""GNN data access on top of the team dataset (contracts/CONTRACTS.md section 1).

Everything about the split, the window and the labels comes from ``data_etl.dataset``:
origin ``t`` -> input ``X[t-12:t]``, target ``X[t:t+12, :, 0]``; step k (1..12) is 5k minutes ahead.
This module only adds the model input encoding and a GPU-resident window batcher.

Paths (all overridable by environment variables, defaults are relative to the repo root):
    GNN_CKPT_ROOT   checkpoints/gnn          run folders <root>/<dataset>/<model>/
    TEAM9_OUTPUTS   outputs                  forecast files outputs/gnn/<dataset>/forecast.parquet ...
    GNN_PROBA       stack                    p_congested variant: stack (gnn.stack) | calibrated
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from data_etl.dataset import TrafficDataset

IN_LEN = 12
OUT_LEN = 12
REPORT_STEPS = (3, 6, 9, 12)  # 15/30/45/60 min, as required by the contract
TIME_FEATURES = ("tod", "dow")  # already in [0, 1): fed to the model unscaled


def default_proba() -> str:
    """Which p_congested to serve / export: "stack" (default: LightGBM on the GNN forecast +
    context, gnn.stack; falls back to "calibrated" for a run without a fitted stack) or
    "calibrated" (forecast only, gnn.congestion). Env GNN_PROBA."""
    return os.environ.get("GNN_PROBA", "stack")


def ckpt_root() -> Path:
    return Path(os.environ.get("GNN_CKPT_ROOT", "checkpoints/gnn"))


def run_dir(dataset: str, model: str) -> Path:
    return ckpt_root() / dataset / model


def outputs_root() -> Path:
    return Path(os.environ.get("TEAM9_OUTPUTS", "outputs"))


def forecast_path(dataset: str, model: str) -> Path:
    """Where the demo (configs/demo.yaml) looks for each model's test forecast."""
    part = "gnn" if model == "gwnet" else f"gnn_{model}"
    return outputs_root() / part / dataset / "forecast.parquet"


def extras_dir(dataset: str) -> Path:
    """Part 4 outputs that are not in the contract: top-k, figures, report tables."""
    return outputs_root() / "gnn" / dataset


def scaler_from_dataset(ds: TrafficDataset) -> dict[str, list[float]]:
    """{feature: [mean, std]} from scaler.json (train split only, speed ignores zeros)."""
    sc = ds.scaler
    return {
        n: [float(m), float(s)]
        for n, m, s in zip(sc["feature_names"], sc["mean"], sc["std"], strict=False)
    }


def encode(
    x: np.ndarray, feature_names: list[str], features: list[str], scaler: dict
) -> np.ndarray:
    """Raw X slice [..., F] (channels = feature_names) -> model input [..., len(features)].

    Missing speed (0) is scaled like any other value, as in the DCRNN / Graph WaveNet code.
    """
    cols = []
    for f in features:
        v = np.asarray(x[..., feature_names.index(f)], np.float32)
        if f not in TIME_FEATURES:
            mean, std = scaler[f]
            v = (v - mean) / std
        cols.append(v)
    return np.stack(cols, axis=-1).astype(np.float32)


class WindowBatcher:
    """Keeps the encoded dataset on one device and cuts windows by origin index.

    get(origins) -> x [B, 12, N, C] (model input), y [B, 12, N] raw speed (0 = missing).
    """

    def __init__(self, ds: TrafficDataset, features: list[str], scaler: dict, device="cpu"):
        names = list(ds.meta["feature_names"])
        X = np.asarray(ds.X)
        self.x = torch.from_numpy(encode(X, names, features, scaler)).to(device)
        self.y = torch.from_numpy(np.ascontiguousarray(X[..., 0], dtype=np.float32)).to(device)
        self.in_off = torch.arange(-IN_LEN, 0, device=device)
        self.out_off = torch.arange(0, OUT_LEN, device=device)
        self.device = device

    def get(self, origins) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.as_tensor(np.asarray(origins), device=self.device)
        return self.x[t[:, None] + self.in_off], self.y[t[:, None] + self.out_off]

    def iterate(self, origins, batch_size: int, shuffle: bool = False, rng=None):
        origins = np.asarray(origins)
        if shuffle:
            origins = (rng or np.random.default_rng()).permutation(origins)
        for i in range(0, len(origins), batch_size):
            yield self.get(origins[i : i + batch_size])


def read_run(rdir: Path) -> dict:
    return json.loads((Path(rdir) / "run.json").read_text())
