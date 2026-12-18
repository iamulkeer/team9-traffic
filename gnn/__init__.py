"""Part 4 - Graph neural networks (STGCN / Graph WaveNet). Contract v1.

Train:    python -m gnn.train --config configs/gnn/gwnet_metr-la.yaml
Post:     python -m gnn.congestion --dataset metr-la --model gwnet      (calibrated p_congested)
          python -m gnn.stack --dataset metr-la --model gwnet           (stacked p_congested, exported)
Export:   python -m gnn.export --dataset metr-la --models gwnet stgcn  (forecast.parquet + extras)
Figures:  python -m gnn.viz --dataset metr-la --model gwnet
Serve:    gnn.predict(x_hist, adj, dataset, model)  loads $GNN_CKPT_ROOT/<dataset>/<model>/
          (default checkpoints/gnn/<dataset>/<model>/: best.pt, run.json, config.yaml, calibration.npz)
See gnn/README.md.
"""

from __future__ import annotations

import numpy as np

_CACHE: dict = {}


def _load(dataset: str, model: str, adj):
    from .data import run_dir

    rdir = run_dir(dataset, model)
    key = (str(rdir), dataset, model)
    if key in _CACHE:
        return _CACHE[key]
    if not (rdir / "best.pt").exists():
        # the demo pipeline falls back to baselines on NotImplementedError
        raise NotImplementedError(f"no trained {model} checkpoint at {rdir} (python -m gnn.train)")
    import json

    import torch
    import yaml

    from data_etl.dataset import load as load_dataset
    from data_etl.dataset import resolve

    from .congestion import Calibrator
    from .stack import Context, Stack
    from .train import build_model

    cfg = yaml.safe_load((rdir / "config.yaml").read_text())
    run = json.loads((rdir / "run.json").read_text())
    meta_path = resolve(dataset) / "meta.json"
    if adj is None:
        adj = np.load(resolve(dataset) / "graph.npz")["adj"]
    names = json.loads(meta_path.read_text())["feature_names"] if meta_path.exists() else None
    net = build_model(cfg, np.asarray(adj, np.float32), "cpu")
    ck = torch.load(rdir / "best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"])  # graph matrices are buffers: restored from the checkpoint
    net.eval()
    cal_path = rdir / "calibration.npz"
    cal = Calibrator.load(cal_path) if cal_path.exists() else None
    stack = None
    if cal is not None and Stack.exists(rdir):
        stack = Stack.load(rdir)
        stack.ctx = Context(load_dataset(dataset), cal.sigma, stack.table)
    _CACHE[key] = (net, run, names or run["features"], cal, stack)
    return _CACHE[key]


def predict(
    x_hist: np.ndarray,
    adj: np.ndarray | None = None,
    dataset: str = "baku-sim",
    model: str = "gwnet",
    proba: str | None = None,
) -> dict:
    """x_hist [12, N, F] raw units, channels as in X.npy -> {"y_pred": [12, N], "p_congested": [12, N]}.

    y_pred is speed in dataset units; p_congested is the probability of speed < 0.6 x free-flow
    at each of the 12 future steps (None if no calibration was fitted). proba picks the variant:
    "calibrated" (forecast only) or "stack" (gnn.stack, if fitted for this run); default from
    GNN_PROBA (calibrated). Raises NotImplementedError if there is no trained model.
    """
    import torch

    from .data import default_proba, encode
    from .train import unscale

    net, run, names, cal, stack = _load(dataset, model, adj)
    x = np.array(x_hist, np.float32)
    if x.ndim != 3 or x.shape[0] != 12 or x.shape[1] != run["n_sensors"]:
        raise ValueError(f"x_hist shape {x.shape}, model expects [12, {run['n_sensors']}, F]")
    # contract: 0 = missing. NaN / inf (e.g. a camera gap merged into the window) would otherwise
    # propagate through the graph convolutions to every sensor's forecast.
    x[~np.isfinite(x)] = 0.0
    feats = torch.from_numpy(encode(x, list(names), run["features"], run["scaler"]))[None]
    with torch.no_grad():
        y = unscale(net(feats), run["scaler"])[0].numpy().astype(np.float32)
    if (proba or default_proba()) == "stack" and stack is not None:
        p = stack.predict_proba(stack.ctx, None, x[None], y[None])[0]
    else:
        p = cal.predict_proba(y[None])[0].astype(np.float32) if cal is not None else None
    return {"y_pred": y, "p_congested": p}
