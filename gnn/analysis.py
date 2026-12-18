"""Robustness analysis of the Part 4 results on the test split (report only, nothing exported).

    python -m gnn.analysis --dataset metr-la

1. Uncertainty: 95% intervals from a day-block bootstrap (whole test days are resampled, so the
   strong within-day correlation is kept). Reported for MAE and congestion PR-AUC, and for the
   paired difference of each model against LightGBM (an interval that excludes 0 = a real gap).
2. Where the error comes from: MAE split by traffic regime at the target time (free-flowing,
   congested, and onset = congested at the target but not at issue time).
3. Onset PR-AUC for every model, including the team baselines (missing from congestion.py).
4. A two-model ensemble (mean of Graph WaveNet and STGCN), to check if combining them helps.

Inputs: the GNN run folders (pred_test.npz, prob_test.npz) and outputs/baselines/<ds>/forecast.parquet.
Writes outputs/gnn/<ds>/analysis/{metrics_ci.csv, regimes.csv, summary.md}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval.forecast_io import frame_to_arrays
from eval.forecast_metrics import get_targets

from .congestion import congested_now, forward_fill
from .data import REPORT_STEPS, extras_dir, outputs_root, run_dir

HORIZONS = tuple(5 * s for s in REPORT_STEPS)
GNN_MODELS = ("gwnet", "stgcn")
REFERENCE = "lightgbm"


# ------------------------------------------------------------------ inputs
def load_models(dataset: str, ds, issue_times) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{model: (y_pred [S,4,N], p_congested [S,4,N])} on the test split, report horizons only."""
    cols = [s - 1 for s in REPORT_STEPS]
    out = {}
    for m in GNN_MODELS:
        rdir = run_dir(dataset, m)
        if not (rdir / "pred_test.npz").exists():
            continue
        pz, qz = np.load(rdir / "pred_test.npz"), np.load(rdir / "prob_test.npz")
        assert np.array_equal(pz["origins"], ds.origins("test"))
        out[m] = (
            pz["pred"][:, cols].astype(np.float32),
            qz["prob"][:, cols].astype(np.float32),
        )
    if all(m in out for m in GNN_MODELS):
        out["gwnet+stgcn"] = tuple((out["gwnet"][i] + out["stgcn"][i]) / 2 for i in (0, 1))
    base = outputs_root() / "baselines" / dataset / "forecast.parquet"
    if base.exists():
        df = pd.read_parquet(base)
        for m in ("lightgbm", "persistence", "ha"):
            d = df[(df["model"] == m) & (df["split"] == "test")]
            if len(d):
                out[m] = frame_to_arrays(d, issue_times, ds.sensor_ids, HORIZONS)
    return out


# ------------------------------------------------------------------ fast weighted metrics
class SortedScores:
    """Pre-sorted scores of one model at one horizon: weighted PR-AUC in O(n) per bootstrap draw."""

    def __init__(self, p: np.ndarray, y: np.ndarray, day: np.ndarray):
        order = np.argsort(-p, kind="mergesort")
        ps = p[order]
        self.y, self.day = y[order].astype(np.float64), day[order]
        # last index of every group of tied scores (sklearn evaluates one threshold per score)
        self.cut = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]

    def pr_auc(self, w_day: np.ndarray) -> float:
        w = w_day[self.day]
        tp = np.cumsum(w * self.y)[self.cut]
        n = np.cumsum(w)[self.cut]
        if tp[-1] <= 0:
            return float("nan")
        prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        rec = tp / tp[-1]
        return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def day_index(issue_times) -> tuple[np.ndarray, int]:
    days = pd.DatetimeIndex(issue_times).normalize()
    codes, uniq = pd.factorize(days)
    return codes.astype(np.int64), len(uniq)


def bootstrap(
    models: dict, y_true, labels, issue_times, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """Point value + 95% day-block bootstrap interval for MAE, PR-AUC and the gap to LightGBM."""
    day_s, n_days = day_index(issue_times)
    rng = np.random.default_rng(seed)
    draws = np.stack([np.bincount(rng.integers(0, n_days, n_days), minlength=n_days)
                      for _ in range(n_boot)]).astype(np.float64)  # fmt: skip
    ones = np.ones(n_days)
    rows = []
    for h, hm in enumerate(HORIZONS):
        yt, lab = y_true[:, h], labels[:, h]
        day = np.broadcast_to(day_s[:, None], yt.shape)
        mae_parts, auc_parts = {}, {}
        for m, (yp, p) in models.items():
            ok = (yt != 0) & np.isfinite(yp[:, h])
            err_day = np.bincount(day[ok], np.abs(yp[:, h] - yt)[ok], minlength=n_days)
            cnt_day = np.bincount(day[ok], minlength=n_days).astype(np.float64)
            mae_parts[m] = (err_day, cnt_day)
            known = (lab >= 0) & np.isfinite(p[:, h])
            auc_parts[m] = SortedScores(p[:, h][known], lab[known] == 1, day[known])

        def mae(m, w, mae_parts=mae_parts):
            e, c = mae_parts[m]
            return (w @ e) / (w @ c)

        for m in models:
            mae_b = draws @ mae_parts[m][0] / (draws @ mae_parts[m][1])
            auc_b = np.array([auc_parts[m].pr_auc(w) for w in draws])
            row = {"model": m, "horizon_min": hm,
                   "MAE": mae(m, ones), "MAE_lo": np.quantile(mae_b, 0.025),
                   "MAE_hi": np.quantile(mae_b, 0.975),
                   "PR_AUC": auc_parts[m].pr_auc(ones), "PR_AUC_lo": np.nanquantile(auc_b, 0.025),
                   "PR_AUC_hi": np.nanquantile(auc_b, 0.975)}  # fmt: skip
            if REFERENCE in models and m != REFERENCE:
                ref_mae = draws @ mae_parts[REFERENCE][0] / (draws @ mae_parts[REFERENCE][1])
                ref_auc = np.array([auc_parts[REFERENCE].pr_auc(w) for w in draws])
                d_mae, d_auc = mae_b - ref_mae, auc_b - ref_auc
                row.update({
                    "dMAE_vs_lgbm": row["MAE"] - mae(REFERENCE, ones),
                    "dMAE_lo": np.quantile(d_mae, 0.025), "dMAE_hi": np.quantile(d_mae, 0.975),
                    "dPR_AUC_vs_lgbm": row["PR_AUC"] - auc_parts[REFERENCE].pr_auc(ones),
                    "dPR_AUC_lo": np.nanquantile(d_auc, 0.025),
                    "dPR_AUC_hi": np.nanquantile(d_auc, 0.975),
                })  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ regimes / onset
def regimes(models: dict, y_true, labels, now) -> pd.DataFrame:
    """MAE by regime at the target time, and onset PR-AUC (road free-flowing at issue time)."""
    from sklearn.metrics import average_precision_score

    rows = []
    for h, hm in enumerate(HORIZONS):
        yt, lab = y_true[:, h], labels[:, h]
        masks = {
            "free_flow": (lab == 0),
            "congested": (lab == 1),
            "onset": (lab == 1) & ~now,
            "recovery": (lab == 0) & now,
        }
        for m, (yp, p) in models.items():
            row = {"model": m, "horizon_min": hm}
            ok = (yt != 0) & np.isfinite(yp[:, h])
            for name, mk in masks.items():
                sel = ok & mk
                row[f"MAE_{name}"] = float(np.abs(yp[:, h] - yt)[sel].mean())
                row[f"n_{name}"] = int(sel.sum())
            known = (lab >= 0) & ~now & np.isfinite(p[:, h])
            yk = lab[known] == 1
            row["onset_PR_AUC"] = float(average_precision_score(yk, p[:, h][known]))
            row["onset_base_rate"] = float(yk.mean())
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ report
def _ci(v, lo, hi, nd=3) -> str:
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def summary_md(
    dataset: str, ci: pd.DataFrame, reg: pd.DataFrame, n_boot: int, unit: str = "mph"
) -> str:
    lines = [f"## Robustness analysis, {dataset} test split", "",
             f"95% intervals: day-block bootstrap, {n_boot} draws (whole test days resampled).", "",
             "### Gap to LightGBM (negative MAE gap / positive PR-AUC gap = better than LightGBM)",
             "", "| Model | Horizon | MAE gap [95% CI] | PR-AUC gap [95% CI] |",
             "| --- | --- | --- | --- |"]  # fmt: skip
    for _, r in ci.dropna(subset=["dMAE_vs_lgbm"]).iterrows():
        if r["model"] in ("persistence", "ha"):
            continue
        lines.append(f"| {r['model']} | {r['horizon_min']} min | "
                     f"{_ci(r['dMAE_vs_lgbm'], r['dMAE_lo'], r['dMAE_hi'])} | "
                     f"{_ci(r['dPR_AUC_vs_lgbm'], r['dPR_AUC_lo'], r['dPR_AUC_hi'])} |")  # fmt: skip
    lines += ["", f"### MAE by regime at the target time ({unit})", "",
              "| Model | Horizon | free-flow | congested | onset | recovery | onset PR-AUC |",
              "| --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    for _, r in reg.iterrows():
        lines.append(f"| {r['model']} | {r['horizon_min']} min | {r['MAE_free_flow']:.2f} | "
                     f"{r['MAE_congested']:.2f} | {r['MAE_onset']:.2f} | {r['MAE_recovery']:.2f} | "
                     f"{r['onset_PR_AUC']:.3f} |")  # fmt: skip
    n = reg[reg["model"] == reg["model"].iloc[0]]
    lines += ["", "Share of known targets per regime (first model): "
              + ", ".join(f"{r['horizon_min']} min: congested {r['n_congested']:,}, onset "
                          f"{r['n_onset']:,}, recovery {r['n_recovery']:,}"
                          for _, r in n.iterrows())]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(dataset: str, n_boot: int = 1000) -> Path:
    y_true, labels, issue_times, ds = get_targets(dataset, "test", REPORT_STEPS)
    models = load_models(dataset, ds, issue_times)
    now = congested_now(ds, ds.origins("test"), forward_fill(np.asarray(ds.X[..., 0])))
    out = extras_dir(dataset) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    ci = bootstrap(models, y_true, labels, issue_times, n_boot=n_boot)
    ci.to_csv(out / "metrics_ci.csv", index=False)
    reg = regimes(models, y_true, labels, now)
    reg.to_csv(out / "regimes.csv", index=False)
    (out / "summary.md").write_text(
        summary_md(dataset, ci, reg, n_boot, ds.meta.get("speed_unit", "mph"))
    )
    print((out / "summary.md").read_text())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    main(a.dataset, a.n_boot)
