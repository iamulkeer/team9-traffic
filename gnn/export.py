"""Write the Part 4 deliverables for a dataset and score them with the shared metrics.

    python -m gnn.export --dataset metr-la --models gwnet stgcn

Contract files (contracts/CONTRACTS.md section 2, test split, 15/30/45/60 min, with p_congested):
    outputs/gnn/<dataset>/forecast.parquet         gwnet   (path used by configs/demo.yaml)
    outputs/gnn_stgcn/<dataset>/forecast.parquet   stgcn
Extras in outputs/gnn/<dataset>/ (not in the contract, for the dashboard / report):
    topk.parquet         10 roads most at risk per issue_time x horizon x model
    metrics.csv          eval.evaluate_forecast on each forecast.parquet
    results_table.md     MAE / RMSE / MAPE + congestion metrics, GNNs next to any baselines found
    congestion_table.md  Part 4 congestion analysis (all roads / onset, vs persistence & calendar)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from data_etl.dataset import load
from eval import evaluate_forecast
from eval.forecast_io import arrays_to_frame

from .congestion import TOP_K, forward_fill
from .data import REPORT_STEPS, extras_dir, forecast_path, outputs_root, run_dir

NAMES = {"gwnet": "Graph WaveNet", "stgcn": "STGCN"}


def topk_frame(ds, model: str, origins, prob, filled, k: int = TOP_K) -> pd.DataFrame:
    """prob [S, H, N] at REPORT_STEPS -> one row per issue_time x horizon x rank."""
    thr = np.asarray(ds.congestion["threshold"], np.float32)
    now = filled[origins - 1]
    cong_now = (now > 0) & (now < thr[None, :])
    top = np.argsort(-prob, axis=2, kind="stable")[:, :, :k]
    s, h, _ = top.shape
    lat, lon = np.asarray(ds.lat), np.asarray(ds.lon)
    sid = np.asarray(ds.sensor_ids).astype(str)
    return pd.DataFrame(
        {
            "dataset": ds.meta["name"],
            "model": model,
            "issue_time": np.repeat(np.asarray(ds.issue_times(origins)), h * k),
            "horizon_min": np.tile(np.repeat(np.array(REPORT_STEPS, np.int16) * 5, k), s),
            "rank": np.tile(np.arange(1, k + 1, dtype=np.int16), s * h),
            "sensor_id": sid[top.ravel()],
            "p_congested": np.take_along_axis(prob, top, axis=2).ravel(),
            "congested_now": np.take_along_axis(
                np.repeat(cong_now[:, None, :], h, 1), top, axis=2
            ).ravel(),
            "lat": lat[top.ravel()],
            "lon": lon[top.ravel()],
        }
    )


def _fmt(r) -> str:
    return f"{r['MAE']:.2f} / {r['RMSE']:.2f} / {r['MAPE']:.2f}%"


def results_table(dataset: str, metrics: pd.DataFrame) -> str:
    """Markdown: GNN rows from metrics, plus any other models' metrics found in outputs/."""
    rows = [metrics.assign(source="Part 4")]
    base = outputs_root() / "baselines" / dataset / "metrics.csv"
    if base.exists():
        b = pd.read_csv(base)
        if "split" in b:
            b = b[b["split"] == "test"]
        rows.append(b.assign(source="baselines"))
    m = pd.concat(rows, ignore_index=True)
    hs = sorted(m["horizon_min"].unique())
    lines = [
        f"## Forecast accuracy, {dataset} test split (shared eval, MAE / RMSE / MAPE)",
        "",
        "| Source | Model | " + " | ".join(f"{h} min" for h in hs) + " |",
        "| --- | --- | " + " | ".join("---" for _ in hs) + " |",
    ]
    for (src, model), g in m.groupby(["source", "model"], sort=False):
        g = g.set_index("horizon_min")
        cells = [_fmt(g.loc[h]) if h in g.index else "" for h in hs]
        lines.append(f"| {src} | {NAMES.get(model, model)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Congestion, shared eval (F1 at p >= 0.5; precision@10 averaged over all issue times)",
        "",
        "| Model | " + " | ".join(f"{h} min PR-AUC / AUROC / F1 / P@10" for h in hs) + " |",
        "| --- | " + " | ".join("---" for _ in hs) + " |",
    ]
    for (_, model), g in m.groupby(["source", "model"], sort=False):
        g = g.set_index("horizon_min")
        if "PR_AUC" not in g or g["PR_AUC"].isna().all():
            continue
        cells = [
            f"{g.loc[h, 'PR_AUC']:.3f} / {g.loc[h, 'AUROC']:.3f} / {g.loc[h, 'F1']:.3f} / "
            f"{g.loc[h, 'precision_at_10']:.3f}"
            for h in hs
        ]
        lines.append(f"| {NAMES.get(model, model)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def congestion_table(dataset: str, models: list[str]) -> str:
    lines = [f"## Congestion analysis, {dataset} test split (Part 4)", ""]
    for model in models:
        res = json.loads((run_dir(dataset, model) / "congestion_metrics.json").read_text())
        hs = list(next(iter(res["test"].values())).keys())
        for subset, title in (
            ("all", "All roads"),
            ("onset", "Onset: road free-flowing at issue time"),
        ):
            lines += [
                f"### {NAMES.get(model, model)}: {title}",
                "",
                "PR-AUC / F1 (threshold from val) / Brier / precision@10 (issue times with a positive)",
                "",
                "| Method | " + " | ".join(f"{h} min" for h in hs) + " |",
                "| --- | " + " | ".join("---" for _ in hs) + " |",
            ]
            for name, by_h in res["test"].items():
                cells = []
                for h in hs:
                    s = by_h[h][subset]
                    cells.append(f"{s.get('pr_auc', np.nan):.3f} / {s['f1']:.3f} / "
                                 f"{s['brier']:.4f} / {s['precision_at_k']:.3f}")  # fmt: skip
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
            f0 = next(iter(res["test"].values()))
            base = [f"{f0[h][subset]['base_rate']:.3f}" for h in hs]
            lines += ["| base rate | " + " | ".join(base) + " |", ""]
    return "\n".join(lines)


def main(dataset: str, models: list[str], proba: str | None = None) -> pd.DataFrame:
    """proba: "stack" (default via GNN_PROBA, falls back to calibrated) or "calibrated"."""
    from .stack import load_test_prob

    ds = load(dataset)
    filled = forward_fill(np.asarray(ds.X[..., 0]))
    out = extras_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    cols = [s - 1 for s in REPORT_STEPS]
    metrics, tops = [], []
    for model in models:
        rdir = run_dir(dataset, model)
        pz = np.load(rdir / "pred_test.npz")
        origins = pz["origins"]
        variant, p_orig, prob, steps = load_test_prob(ds, rdir, proba)
        assert np.array_equal(origins, p_orig) and np.array_equal(origins, ds.origins("test"))
        pred = pz["pred"].astype(np.float32)[:, cols]
        prob = prob[:, [steps.index(s) for s in REPORT_STEPS]]
        print(f"{model}: p_congested = {variant}", flush=True)
        fc = arrays_to_frame(pred, ds.issue_times(origins), ds.sensor_ids, model, dataset,
                             "test", REPORT_STEPS, p_congested=prob)  # fmt: skip
        path = forecast_path(dataset, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        fc.to_parquet(path, index=False)
        m = evaluate_forecast(path, dataset, split="test")
        metrics.append(m)
        tops.append(topk_frame(ds, model, origins, prob, filled))
        print(f"{path}  {len(fc):,} rows  {path.stat().st_size / 1e6:.1f} MB")
    metrics = pd.concat(metrics, ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    tk = pd.concat(tops, ignore_index=True)
    for c in ("dataset", "model", "sensor_id"):
        tk[c] = tk[c].astype("category")
    tk.to_parquet(out / "topk.parquet", index=False)
    (out / "results_table.md").write_text(results_table(dataset, metrics))
    (out / "congestion_table.md").write_text(congestion_table(dataset, models))
    print(f"{out / 'topk.parquet'}  {len(tk):,} rows")
    print(metrics.round(3).to_string(index=False))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="+", default=["gwnet", "stgcn"])
    ap.add_argument(
        "--proba",
        choices=["calibrated", "stack"],
        help="p_congested variant (default: $GNN_PROBA or stack)",
    )
    a = ap.parse_args()
    main(a.dataset, a.models, a.proba)
