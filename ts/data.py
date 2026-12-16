"""Window + normalisation layer for the Part 3 forecasters (contract v1).

Input for origin t:  X[t-12:t]  (12 x 5-min steps, all channels)
Target for origin t: speed X[t:t+12, :, 0] and congestion labels[t:t+12]

Model channels (C = F + 1), per sensor and step:
    0  speed, standardised with scaler.json; 0 where the sensor is missing
    1  missing flag (speed == 0), so the model knows a 0 means "no reading"
    2.. remaining dataset features (tod, dow, ... ), standardised with scaler.json
"""

from __future__ import annotations

import numpy as np

from data_etl.dataset import IN_LEN, OUT_LEN, load


def _std(std: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(std, np.float64) > 0, std, 1.0).astype(np.float32)


def encode_features(X: np.ndarray, scaler: dict) -> np.ndarray:
    """Raw X [..., F] (channel 0 = speed, 0 = missing) -> [..., F + 1] model channels."""
    mean = np.asarray(scaler["mean"], np.float32)
    std = _std(scaler["std"])
    X = np.asarray(X, np.float32)
    raw = X[..., 0]
    miss = (raw <= 0).astype(np.float32)
    speed = np.where(miss > 0, 0.0, (raw - mean[0]) / std[0])
    others = (X[..., 1:] - mean[1:]) / std[1:]
    others = np.nan_to_num(others, nan=0.0)
    return np.concatenate([speed[..., None], miss[..., None], others], axis=-1).astype(np.float32)


def speed_scale(scaler: dict) -> tuple[float, float]:
    return float(scaler["mean"][0]), float(_std(scaler["std"])[0])


class Prepared:
    """Whole dataset on one device, windows gathered by index (no copies per batch)."""

    def __init__(self, dataset: str, device="cpu"):
        import torch

        ds = load(dataset, mmap=False)
        self.ds = ds
        self.device = device
        self.name = ds.meta["name"]
        self.N = ds.N
        self.n_feat = ds.X.shape[2] + 1
        self.speed_mean, self.speed_std = speed_scale(ds.scaler)
        X = np.asarray(ds.X, np.float32)
        self.feat = torch.from_numpy(encode_features(X, ds.scaler)).to(device)
        self.speed = torch.from_numpy(np.ascontiguousarray(X[..., 0])).to(device)
        self.labels = torch.from_numpy(np.asarray(ds.labels, np.int8).astype(np.int64)).to(device)
        self._in_off = torch.arange(-IN_LEN, 0, device=device)
        self._out_off = torch.arange(0, OUT_LEN, device=device)

    def batch(self, origins):
        """origins (array-like of ints) -> x [B,12,N,C], speed [B,12,N], labels [B,12,N]."""
        import torch

        t = torch.as_tensor(np.asarray(origins), dtype=torch.long, device=self.device)
        x = self.feat[t[:, None] + self._in_off]
        yi = t[:, None] + self._out_off
        return x, self.speed[yi], self.labels[yi]

    def targets_np(self, origins):
        """Ground truth for evaluation: speed [S,12,N] (0 = missing), labels [S,12,N] (-1 unknown)."""
        t = np.asarray(origins)
        yi = t[:, None] + np.arange(OUT_LEN)[None, :]
        return (
            np.asarray(self.ds.X[..., 0])[yi].astype(np.float32),
            np.asarray(self.ds.labels)[yi].astype(np.int8),
        )
