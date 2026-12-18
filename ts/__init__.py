"""Part 3 - Time-series forecasting (LSTM / GRU / Transformer / PatchTST). Contract v1.

Train:   python -m ts.train --dataset metr-la --model lstm
Report:  python -m ts.report --dataset metr-la
Serve:   ts.predict(x_hist, dataset, model)   (loads checkpoints/ts/<dataset>/<model>/best.pt,
         or $TS_CKPT_ROOT/<dataset>/<model>/best.pt)
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_CACHE: dict = {}


def _load(dataset: str, model: str):
    key = (dataset, model)
    if key not in _CACHE:
        import json

        import torch

        from data_etl.dataset import resolve

        from .data import encode_features
        from .models import Forecaster

        root = Path(os.environ.get("TS_CKPT_ROOT", "checkpoints/ts"))
        path = root / dataset / model / "best.pt"
        if not path.exists():
            # demo pipeline falls back to baselines on NotImplementedError
            raise NotImplementedError(
                f"no trained {model} checkpoint at {path} (run python -m ts.train)"
            )
        ck = torch.load(path, map_location="cpu")
        cfg = ck["cfg"]
        net = Forecaster(**cfg)
        net.load_state_dict(ck["model"])
        net.eval()
        scaler = json.loads((resolve(dataset) / "scaler.json").read_text())
        _CACHE[key] = (net, scaler, encode_features, cfg)
    return _CACHE[key]


def predict(x_hist: np.ndarray, dataset: str = "baku-sim", model: str = "lstm") -> dict:
    """x_hist [12, N, F] raw units (same channels as X.npy) -> {"y_pred": [12, N],
    "p_congested": [12, N], "q10": None, "q90": None}.  Speed in dataset units."""
    import torch

    net, scaler, encode_features, cfg = _load(dataset, model)
    x = np.asarray(x_hist, np.float32)
    if x.shape[0] != cfg["in_len"] or x.shape[1] != cfg["n_sensors"]:
        raise ValueError(
            f"x_hist shape {x.shape} does not match model {cfg['in_len']} x {cfg['n_sensors']}"
        )
    feats = torch.from_numpy(encode_features(x, scaler))[None]
    with torch.no_grad():
        sp, lg = net(feats)
    mean, std = float(scaler["mean"][0]), float(scaler["std"][0] or 1.0)
    y = sp[0].numpy() * std + mean
    p = torch.sigmoid(lg[0]).numpy()
    return {
        "y_pred": y.astype(np.float32),
        "p_congested": p.astype(np.float32),
        "q10": None,
        "q90": None,
    }
