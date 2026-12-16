"""THE shared evaluation module (Parts 1-5 compute metrics only through this file).

Regression: masked MAE, RMSE, MAPE at 15/30/45/60 min (steps 3/6/9/12 of 5-min data).
    Mask = ground-truth speed == 0 (missing in METR-LA/PEMS-BAY), DCRNN convention.
    MAPE is reported in percent.
Congestion: F1 (threshold 0.5 on p_congested) and AUROC, labels from labels.npy
    (1 congested, 0 free, -1 unknown -> excluded).

Typical use
    from eval import evaluate_forecast
    table = evaluate_forecast("outputs/lstm/forecast.parquet", "metr-la", split="test")

or, from arrays inside a training loop
    from eval import evaluate_arrays
    res = evaluate_arrays(y_true, y_pred)       # [S,12,N] each, dataset units (NOT scaled)

CLI
    python -m eval.forecast_metrics --forecast outputs/x/forecast.parquet --dataset metr-la
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = (3, 6, 9, 12)  # steps
STEP_MIN = 5


# ---------------------------------------------------------------- regression
def _mask(y_true, null_val=0.0, y_pred=None):
    m = ~np.isnan(y_true) if np.isnan(null_val) else (y_true != null_val) & ~np.isnan(y_true)
    if y_pred is not None:
        m &= ~np.isnan(y_pred)
    return m


def masked_mae(y_pred, y_true, null_val=0.0) -> float:
    y_pred, y_true = np.asarray(y_pred, np.float64), np.asarray(y_true, np.float64)
    m = _mask(y_true, null_val, y_pred)
    return float(np.abs(y_pred[m] - y_true[m]).mean()) if m.any() else float("nan")


def masked_rmse(y_pred, y_true, null_val=0.0) -> float:
    y_pred, y_true = np.asarray(y_pred, np.float64), np.asarray(y_true, np.float64)
    m = _mask(y_true, null_val, y_pred)
    return float(np.sqrt(np.square(y_pred[m] - y_true[m]).mean())) if m.any() else float("nan")


def masked_mape(y_pred, y_true, null_val=0.0, eps=1e-3) -> float:
    y_pred, y_true = np.asarray(y_pred, np.float64), np.asarray(y_true, np.float64)
    m = _mask(y_true, null_val, y_pred) & (np.abs(y_true) > eps)
    if not m.any():
        return float("nan")
    return float((np.abs(y_pred[m] - y_true[m]) / np.abs(y_true[m])).mean() * 100)


def _pick(arr, horizons, H):
    """arr [S,H,N]; H == 12 -> select horizon steps; H == len(horizons) -> as is."""
    if arr.shape[1] == 12:
        return arr[:, [h - 1 for h in horizons], :]
    if arr.shape[1] == len(horizons):
        return arr
    raise ValueError(f"horizon axis {arr.shape[1]} must be 12 or {len(horizons)}")


def horizon_metrics(y_true, y_pred, horizons=HORIZONS, null_val=0.0, step_min=STEP_MIN):
    """y_true, y_pred [S,12,N] (or [S,len(horizons),N]) -> DataFrame per horizon."""
    yt = _pick(np.asarray(y_true), horizons, np.asarray(y_true).shape[1])
    yp = _pick(np.asarray(y_pred), horizons, np.asarray(y_pred).shape[1])
    rows = []
    for i, h in enumerate(horizons):
        t, p = yt[:, i], yp[:, i]
        valid = _mask(t, null_val)
        rows.append(
            {
                "horizon_min": h * step_min,
                "MAE": masked_mae(p, t, null_val),
                "RMSE": masked_rmse(p, t, null_val),
                "MAPE": masked_mape(p, t, null_val),
                "coverage": float((~np.isnan(p) & valid).sum() / max(valid.sum(), 1)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- congestion
def speed_to_pcong(y_pred, threshold, freeflow, temperature=0.1):
    """Turn a speed forecast into a soft congestion probability (for models without a p head).

    p = sigmoid((threshold - speed) / (temperature * freeflow)), broadcast over the sensor axis.
    """
    thr = np.asarray(threshold, np.float64)
    ff = np.asarray(freeflow, np.float64)
    z = (thr - np.asarray(y_pred, np.float64)) / (temperature * ff)
    return (1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))).astype(np.float32)


def congestion_metrics(labels, p_congested, threshold=0.5) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    lab = np.asarray(labels).reshape(-1)
    p = np.asarray(p_congested, np.float64).reshape(-1)
    m = (lab >= 0) & ~np.isnan(p)
    if m.sum() == 0:
        return {
            "F1": np.nan,
            "AUROC": np.nan,
            "PR_AUC": np.nan,
            "Brier": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "pos_rate": np.nan,
        }
    y, p = lab[m].astype(int), np.clip(p[m], 0.0, 1.0)
    yhat = (p >= threshold).astype(int)
    has_both = 0 < y.sum() < len(y)
    auroc = roc_auc_score(y, p) if has_both else np.nan
    pr_auc = average_precision_score(y, p) if has_both else np.nan
    return {
        "F1": float(f1_score(y, yhat, zero_division=0)),
        "AUROC": float(auroc),
        "PR_AUC": float(pr_auc),
        "Brier": float(brier_score_loss(y, p)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "pos_rate": float(y.mean()),
    }


def precision_at_k(labels, p_congested, k: int = 10) -> float:
    """Mean precision of the top-k highest-risk sensors per forecast origin."""
    lab = np.asarray(labels)
    p = np.asarray(p_congested, np.float64)
    if lab.ndim == 1:
        lab = lab[None, :]
        p = p[None, :]
    scores = []
    for y_row, p_row in zip(lab, p, strict=True):
        m = (y_row >= 0) & ~np.isnan(p_row)
        if not m.any():
            continue
        kk = min(k, int(m.sum()))
        top_idx = np.argsort(-p_row[m], kind="mergesort")[:kk]
        scores.append(float((y_row[m][top_idx] == 1).mean()))
    return float(np.mean(scores)) if scores else float("nan")


# ---------------------------------------------------------------- end-to-end
def evaluate_arrays(
    y_true, y_pred, labels=None, p_congested=None, horizons=HORIZONS, null_val=0.0
) -> pd.DataFrame:
    df = horizon_metrics(y_true, y_pred, horizons, null_val)
    if labels is not None and p_congested is not None:
        lab = _pick(np.asarray(labels), horizons, np.asarray(labels).shape[1])
        pc = _pick(np.asarray(p_congested), horizons, np.asarray(p_congested).shape[1])
        cm = [congestion_metrics(lab[:, i], pc[:, i]) for i in range(len(horizons))]
        for k in ("F1", "AUROC", "PR_AUC", "Brier"):
            df[k] = [c[k] for c in cm]
        df["precision_at_10"] = [
            precision_at_k(lab[:, i], pc[:, i], k=10) for i in range(len(horizons))
        ]
    return df


def get_targets(dataset, split="test", horizons=HORIZONS):
    """Ground truth for a split: (y_true [S,H,N], labels [S,H,N], issue_times, ds)."""
    from data_etl.dataset import load

    ds = load(dataset)
    t = ds.origins(split)
    steps = np.asarray(horizons) - 1  # step k is at index t + k - 1
    idx = t[:, None] + steps[None, :]
    y_true = np.asarray(ds.X[..., 0])[idx]  # [S,H,N]
    labels = np.asarray(ds.labels)[idx]
    return y_true, labels, ds.issue_times(t), ds


def evaluate_forecast(forecast, dataset, split="test", horizons=HORIZONS) -> pd.DataFrame:
    """forecast: path or DataFrame in forecast.parquet format. One row per model x horizon."""
    from .forecast_io import frame_to_arrays, read_forecast

    df = read_forecast(forecast) if isinstance(forecast, (str, Path)) else forecast
    df = df[df["split"] == split] if "split" in df else df
    y_true, labels, issue, ds = get_targets(dataset, split, horizons)
    out = []
    for model, g in df.groupby("model", sort=False):
        y_pred, p = frame_to_arrays(g, issue, ds.sensor_ids, [h * STEP_MIN for h in horizons])
        has_p = not np.all(np.isnan(p))
        if not has_p:  # derive soft probability from speed
            p = speed_to_pcong(y_pred, ds.congestion["threshold"], ds.congestion["freeflow"])
        res = evaluate_arrays(y_true, y_pred, labels, p, horizons)
        res.insert(0, "model", model)
        res.insert(1, "dataset", ds.meta["name"])
        res["p_source"] = "model" if has_p else "from_speed"
        out.append(res)
    return pd.concat(out, ignore_index=True)


def summary_table(results: pd.DataFrame, metric="MAE") -> pd.DataFrame:
    """model x horizon table, e.g. MAE at 15/30/45/60 for the report."""
    t = results.pivot_table(index=["dataset", "model"], columns="horizon_min", values=metric)
    t.columns = [f"{metric}@{c}" for c in t.columns]
    return t.round(3)


def log_to_mlflow(results: pd.DataFrame):
    import mlflow

    for _, r in results.iterrows():
        h = int(r["horizon_min"])
        for k in ("MAE", "RMSE", "MAPE", "F1", "AUROC", "PR_AUC", "Brier", "precision_at_10"):
            if k in r and pd.notna(r[k]):
                mlflow.log_metric(f"{k}_{h}min", float(r[k]))


def main():
    ap = argparse.ArgumentParser(description="Evaluate forecast.parquet with the shared metrics")
    ap.add_argument("--forecast", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None, help="write metrics csv here")
    a = ap.parse_args()
    res = evaluate_forecast(a.forecast, a.dataset, a.split)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(a.out, index=False)
        Path(a.out).with_suffix(".json").write_text(json.dumps(res.to_dict("records"), indent=1))


if __name__ == "__main__":
    main()
