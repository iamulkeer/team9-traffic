"""Figures and error analysis for the report (Part 3).

python -m ts.plots --dataset metr-la
-> outputs/ts/<dataset>/figures/*.png   and   analysis.csv (the numbers behind the figures)

Needs outputs/ts/<dataset>/forecast.parquet, outputs/baselines/<dataset>/**/forecast.parquet and
the history.json files written by ts.train. All numbers are on the test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval.forecast_io import frame_to_arrays
from eval.forecast_metrics import get_targets, speed_to_pcong

from .report import TS_MODELS, find_forecasts, models_in, read_model

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# fixed colour per model; the two reference baselines are neutral greys
STYLE = {
    "lstm": ("#257de0", "-", "LSTM"),
    "gru": ("#f47230", "-", "GRU"),
    "transformer": ("#00b894", "-", "Transformer"),
    "patchtst": ("#a0307a", "-", "PatchTST"),
    "lightgbm": ("#191919", "-", "LightGBM"),
    "sarima": ("#191919", (0, (5, 2)), "SARIMA"),
    "persistence": ("#8a8a8a", "-", "Persistence"),
    "ha": ("#8a8a8a", (0, (1, 1.5)), "Historical average"),
}
MARK = {"lstm": "o", "gru": "s", "transformer": "^", "patchtst": "D"}  # second cue besides colour
MIN = [15, 30, 45, 60]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2,
    "legend.frameon": False, "savefig.dpi": 170, "savefig.bbox": "tight",
})  # fmt: skip


def line(ax, m, x, y, marker=True, **kw):
    c, ls, lab = STYLE[m]
    marker = MARK.get(m, ".") if marker else None
    ax.plot(x, y, color=c, ls=ls, marker=marker, ms=5, mec="white", mew=0.8, label=lab, **kw)


def legend(fig, ax, ncol=4):
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))


def load_all(dataset: str, base: Path, ts_fc: Path):
    """-> preds {model: (y [S,4,N], p [S,4,N])}, y_true, labels, last speed/label, ds."""
    yt, lab, issue, ds = get_targets(dataset, "test")
    preds = {}
    cols = ["issue_time", "horizon_min", "sensor_id", "y_pred", "p_congested"]
    for root in (base, ts_fc):
        for path in find_forecasts(root):
            for m in models_in(path):
                if m in STYLE and m not in preds:
                    f = read_model(path, m, dataset, "test", cols)
                    y, p = frame_to_arrays(f, issue, ds.sensor_ids, MIN)
                    if np.isnan(p).all():
                        p = speed_to_pcong(y, ds.congestion["threshold"], ds.congestion["freeflow"])
                    preds[m] = (y, p)
    return {m: preds[m] for m in STYLE if m in preds}, yt, np.asarray(lab), issue, ds


def mae(y, yt, mask):
    return float(np.abs(y - yt)[mask].mean()) if mask.any() else np.nan


def bootstrap_diff(ya, yb, yt, day, n=2000, seed=0):
    """Mean of MAE(a) - MAE(b) with a 95 % CI, resampling whole days (errors are autocorrelated)."""
    ok = yt > 0
    d = np.where(ok, np.abs(ya - yt) - np.abs(yb - yt), 0.0).sum(1)
    _, g = np.unique(day, return_inverse=True)
    s, c = np.bincount(g, d), np.bincount(g, ok.sum(1))
    idx = np.random.default_rng(seed).integers(0, len(s), (n, len(s)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(b, [2.5, 97.5])


def fig_data(ds, out):
    x = np.asarray(ds.X[..., 0], np.float64)
    lab = np.asarray(ds.labels)
    hour = ds.timestamps.hour + ds.timestamps.minute / 60
    wk = np.asarray(ds.timestamps.dayofweek < 5)
    tr = np.arange(len(x)) < ds.splits["train"][1]  # describe TRAIN only
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for sel, c, nm in ((wk, "#257de0", "Weekday"), (~wk, "#f47230", "Weekend")):
        hs = np.unique(hour)
        spd, cg = [], []
        for h in hs:
            r = np.asarray(hour == h) & sel & tr
            v, lb = x[r], lab[r]
            spd.append(v[v > 0].mean())
            cg.append((lb == 1).sum() / max(1, (lb >= 0).sum()) * 100)
        ax[0].plot(hs, spd, color=c, label=nm)
        ax[1].plot(hs, cg, color=c, label=nm)
    ax[0].set(title="Mean speed by time of day", xlabel="Hour", ylabel=ds.meta["speed_unit"])
    ax[1].set(title="Share of readings congested", xlabel="Hour", ylabel="%")
    for a in ax[:2]:
        a.set_xticks(range(0, 25, 4))
    ax[0].legend()
    names = ["train", "val", "test"]
    miss = [(x[slice(*ds.splits[s])] == 0).mean() * 100 for s in names]
    b = ax[2].bar(names, miss, width=0.35, color="#257de0")
    ax[2].bar_label(b, fmt="%.2f%%", color=INK)
    ax[2].set(title="Missing readings by split", ylabel="%")
    ax[2].grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "01_data.png")


def fig_training(name, ck_root, out):
    hist = {}
    for m in TS_MODELS:
        p = ck_root / name / m / "history.json"
        if p.exists():
            hist[m] = pd.DataFrame(json.loads(p.read_text()))
    if not hist:
        return
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    for a, (k, t) in zip(
        ax,
        (("train_loss", "Training loss"), ("val_MAE", "Validation MAE (all 12 steps)"),
         ("val_PR_AUC", "Validation PR-AUC")),
        strict=True,
    ):  # fmt: skip
        for m, h in hist.items():
            line(a, m, h["epoch"], h[k], marker=None)
        a.set(title=t, xlabel="Epoch")
    legend(fig, ax[0])
    fig.tight_layout()
    fig.savefig(out / "02_training_curves.png")


def fig_metrics(res, unit, out):
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.6))
    spec = (("MAE", f"MAE ({unit}), lower is better"), ("RMSE", f"RMSE ({unit}), lower is better"),
            ("MAPE", "MAPE (%), lower is better"), ("PR_AUC", "PR-AUC, higher is better"),
            ("F1", "F1 at p ≥ 0.5, higher is better"), ("Brier", "Brier score, lower is better"))  # fmt: skip
    for a, (k, t) in zip(ax.flat, spec, strict=True):
        for m in STYLE:
            r = res[res["model"] == m].sort_values("horizon_min")
            if len(r):
                line(a, m, r["horizon_min"], r[k])
        a.set(title=t, xticks=MIN, xlabel="Minutes ahead")
    legend(fig, ax[0, 0], 8)
    fig.tight_layout()
    fig.savefig(out / "03_metrics_by_horizon.png")


def fig_regimes(preds, yt, lab, issue, ds, unit, out, rows):
    """Where the error is: by hour at 60 min, free vs congested, and congestion onset."""
    hour = np.asarray(issue.hour)
    tgt_hour = (hour + 1) % 24  # 60 min ahead
    last = np.asarray(ds.labels)[ds.origins("test") - 1]  # state at issue time
    show = [m for m in preds if m not in ("sarima",)]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for m in show:
        y, p = preds[m]
        line(ax[0], m, range(24), [mae(y[tgt_hour == h, 3], yt[tgt_hour == h, 3],
             yt[tgt_hour == h, 3] > 0) for h in range(24)], marker=None)  # fmt: skip
        cg = [mae(y[:, i], yt[:, i], lab[:, i] == 1) for i in range(4)]
        line(ax[1], m, MIN, cg)
        rec = []
        for i, h in enumerate(MIN):
            onset = (last == 0) & (lab[:, i] == 1)  # free now, congested at the target
            calm = (last == 0) & (lab[:, i] == 0)
            hit, fa = (p[:, i] >= 0.5) & onset, (p[:, i] >= 0.5) & calm
            rec.append(hit.sum() / onset.sum() * 100)
            rows.append(dict(model=m, horizon_min=h, mae_congested=cg[i],
                             mae_free=mae(y[:, i], yt[:, i], lab[:, i] == 0),
                             onset_recall=hit.sum() / onset.sum(),
                             onset_precision=hit.sum() / max(1, hit.sum() + fa.sum())))  # fmt: skip
        line(ax[2], m, MIN, rec)
    ax[0].set(title="60-min MAE by target hour", xlabel="Hour of day", ylabel=unit)
    ax[0].set_xticks(range(0, 25, 4))
    ax[1].set(title="MAE when the road is congested", xticks=MIN, xlabel="Minutes ahead",
              ylabel=unit)  # fmt: skip
    ax[2].set(title="Onsets caught (free now, jam later)", xticks=MIN, xlabel="Minutes ahead",
              ylabel="Recall, %")  # fmt: skip
    legend(fig, ax[0], 7)
    fig.tight_layout()
    fig.savefig(out / "04_error_analysis.png")


def fig_probability(preds, lab, out):
    from sklearn.metrics import precision_recall_curve

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    l3 = lab[:, 3]
    ok = l3 >= 0
    for m in [m for m in preds if m not in ("sarima", "ha")]:
        p, y = preds[m][1][:, 3][ok], (l3[ok] == 1).astype(int)
        pr, rc, _ = precision_recall_curve(y, p)
        k = np.linspace(0, len(pr) - 1, 2000).astype(int)
        line(ax[0], m, rc[k], pr[k], marker=None)
        b = np.clip((p * 10).astype(int), 0, 9)
        n = np.bincount(b, minlength=10)
        keep = n > 500
        line(ax[1], m, (np.bincount(b, p, 10) / np.maximum(n, 1))[keep],
             (np.bincount(b, y, 10) / np.maximum(n, 1))[keep])  # fmt: skip
    ax[1].plot([0, 1], [0, 1], color=INK2, lw=1.5, ls=(0, (6, 4)), label="Perfect calibration")
    ax[0].set(title="Precision-recall, 60 min ahead", xlabel="Recall", ylabel="Precision")
    ax[1].set(title="Calibration, 60 min ahead", xlabel="Forecast probability",
              ylabel="Observed frequency")  # fmt: skip
    legend(fig, ax[1], 4)
    fig.tight_layout()
    fig.savefig(out / "05_congestion_probability.png")


def fig_example(preds, yt, lab, issue, ds, unit, best, out):
    """Sensor with the median congestion rate among clearly congested ones, its first 3 weekdays."""
    rate = (lab[:, 0] == 1).mean(0)
    miss = (yt[:, 0] == 0).mean(0)
    cand = np.where((rate > 0.15) & (miss < np.median(miss) + 0.02))[0]
    cand = cand if len(cand) else np.array([rate.argmax()])
    n = cand[np.argsort(rate[cand])[len(cand) // 2]]
    days = pd.DatetimeIndex(issue.normalize().unique())
    full = [d for d in days if d.dayofweek < 5 and (issue.normalize() == d).sum() == 288
            and (yt[issue.normalize() == d, 0, n] == 0).mean() < 0.05][:3]  # fmt: skip
    if not full:
        return
    fig, ax = plt.subplots(len(full), 1, figsize=(11, 2.5 * len(full)), squeeze=False)
    thr = ds.congestion["threshold"][n]
    for a, d in zip(ax[:, 0], full, strict=True):
        t = issue + pd.Timedelta("60min")
        r = np.asarray(t.normalize() == d)
        h = np.asarray(t[r].hour + t[r].minute / 60)
        truth = yt[r, 3, n]
        a.plot(h, np.where(truth > 0, truth, np.nan), color=INK, lw=1.4, label="Measured")
        for m in (best, "persistence"):
            if m in preds:
                c, _, nm = STYLE[m]
                a.plot(
                    h, preds[m][0][r, 3, n], color=c, lw=1.8, label=f"{nm}, issued 60 min before"
                )
        a.axhline(
            thr, color=INK2, lw=1.5, ls=(0, (6, 4)), label=f"Congestion limit {thr:.0f} {unit}"
        )
        a.set(title=f"Sensor {ds.sensor_ids[n]}, {d:%a %d %b %Y}", ylabel=unit, xlim=(0, 24))
        a.set_xticks(range(0, 25, 4))
    ax[-1, 0].set_xlabel("Hour of day")
    legend(fig, ax[0, 0])
    fig.tight_layout()
    fig.savefig(out / "06_example_forecasts.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="metr-la")
    ap.add_argument("--baselines", default=None)
    ap.add_argument("--out", default=None, help="default outputs/ts/<dataset>")
    ap.add_argument("--ckpt-root", default="checkpoints/ts")
    a = ap.parse_args(argv)
    root = Path(a.out or f"outputs/ts/{a.dataset}")
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)

    res = pd.read_csv(root / "comparison_full.csv")
    preds, yt, lab, issue, ds = load_all(
        a.dataset, Path(a.baselines or f"outputs/baselines/{a.dataset}"), root / "forecast.parquet"
    )
    unit = ds.meta["speed_unit"]
    ts = res[res["model"].isin(TS_MODELS)]
    best = ts.groupby("model")["MAE"].mean().idxmin()
    rows: list[dict] = []
    fig_data(ds, out)
    fig_training(ds.meta["name"], Path(a.ckpt_root), out)
    fig_metrics(res, unit, out)
    fig_regimes(preds, yt, lab, issue, ds, unit, out, rows)
    fig_probability(preds, lab, out)
    fig_example(preds, yt, lab, issue, ds, unit, best, out)
    pd.DataFrame(rows).to_csv(root / "analysis.csv", index=False)

    boot = []
    day = np.asarray(issue.normalize())
    for m in TS_MODELS:
        for ref in ("lightgbm", "persistence"):
            if m in preds and ref in preds:
                for i, h in enumerate(MIN):
                    d, lo, hi = bootstrap_diff(
                        preds[m][0][:, i], preds[ref][0][:, i], yt[:, i], day
                    )
                    boot.append(dict(model=m, versus=ref, horizon_min=h, mae_diff=d, lo95=lo, hi95=hi))  # fmt: skip
    pd.DataFrame(boot).to_csv(root / "significance.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(boot).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
