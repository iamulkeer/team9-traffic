import json

import numpy as np

from data_etl.dataset import load, window_origins
from data_etl.graph import gaussian_adjacency


def test_processed_format(mock_env):
    ds = load("mock-la")
    T, N, F = ds.X.shape
    assert ds.feature_names == ["speed", "tod", "dow"] and F == 3
    assert ds.labels.shape == (T, N) and set(np.unique(ds.labels)) <= {-1, 0, 1}
    assert ((np.asarray(ds.labels) == -1) == (np.asarray(ds.X[..., 0]) == 0)).all()
    assert ds.adj.shape == (N, N) and len(ds.sensor_ids) == N
    s = ds.splits
    assert s["train"][0] == 0 and s["train"][1] == s["val"][0] and s["val"][1] == s["test"][0]
    assert s["test"][1] == T
    assert abs(s["train"][1] / T - 0.7) < 0.01 and abs((s["val"][1] - s["val"][0]) / T - 0.1) < 0.01
    # scaler is computed on train only, ignoring missing zeros
    tr = np.asarray(ds.X[: s["train"][1], :, 0])
    assert abs(ds.scaler["mean"][0] - tr[tr > 0].mean()) < 1e-3
    for f in ("series.parquet", "graph.npz", "X.npy", "splits.json", "scaler.json"):
        assert (ds.path / f).exists()
    assert json.loads((ds.path / "meta.json").read_text())["contract_version"] == "v1"


def test_windows_do_not_leak():
    splits = {"train": [0, 70], "val": [70, 90], "test": [90, 130]}
    tr, va, te = (window_origins(splits, k) for k in ("train", "val", "test"))
    assert tr[0] == 12 and tr[-1] + 12 == 70  # whole target window inside its split
    assert va[0] == 70 and va[-1] + 12 == 90
    assert te[0] == 90 and te[-1] == 118
    assert len(window_origins({"val": [0, 5]}, "val")) == 0


def test_gaussian_adjacency_threshold():
    d = np.array([[0, 100, np.inf], [100, 0, 5000], [np.inf, 5000, 0]], dtype=np.float32)
    w = gaussian_adjacency(d, 0.1)
    assert w[0, 0] == 1 and w[0, 2] == 0 and 0 < w[0, 1] <= 1
    assert (w[(w > 0)] >= 0.1).all()
