"""Comparison table: Part 3 models vs. classical baselines, on the same test split.

python -m ts.report --dataset metr-la
-> outputs/ts/<dataset>/comparison.csv       team format: source, model, dataset, horizon_min, mae, rmse, mape
   outputs/ts/<dataset>/comparison_full.csv  + F1, AUROC, PR_AUC, Brier, precision_at_10
   outputs/ts/<dataset>/comparison.md        MAE and PR-AUC by horizon, for the report
   outputs/ts/<dataset>/seeds.csv            mean and std over seeds, if metrics_<model>_seed<k>.csv exist

Forecast files are read one model at a time: all models on PEMS-BAY do not fit in memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from eval.forecast_metrics import evaluate_forecast

TS_MODELS = ("lstm", "gru", "transformer", "patchtst")
METRICS = ["MAE", "RMSE", "MAPE", "F1", "AUROC", "PR_AUC", "Brier", "precision_at_10"]


def find_forecasts(root: Path) -> list[Path]:
    """`root` is a forecast file, or a folder searched recursively for forecast.parquet."""
    if root.is_file():
        return [root]
    return sorted(root.rglob("forecast.parquet"))


def models_in(path: Path) -> list[str]:
    f = pq.ParquetFile(path)
    names: set[str] = set()
    for i in range(f.num_row_groups):
        names |= set(pc.unique(f.read_row_group(i, columns=["model"])["model"]).to_pylist())
    return sorted(names)


def read_model(path: Path, model: str, dataset: str, split: str, columns=None) -> pd.DataFrame:
    flt = [("model", "==", model), ("dataset", "==", dataset), ("split", "==", split)]
    return pd.read_parquet(path, filters=flt, columns=columns)


def seed_table(out_dir: Path, dataset: str) -> pd.DataFrame | None:
    frames = []
    for m in TS_MODELS:
        runs = [out_dir / f"metrics_{m}.csv", *sorted(out_dir.glob(f"metrics_{m}_seed*.csv"))]
        runs = [r for r in runs if r.exists()]
        if len(runs) > 1:
            d = pd.concat([pd.read_csv(r) for r in runs])
            frames.append(d.assign(model=m))
    if not frames:
        return None
    g = pd.concat(frames).groupby(["model", "horizon_min"])[METRICS]
    t = g.mean().join(g.std(), lsuffix="_mean", rsuffix="_std")
    t["n_seeds"] = g.size()
    t.insert(0, "dataset", dataset)
    return t.reset_index()


def build(dataset: str, baselines: Path, ts_fc: Path, out_dir: Path, split: str = "test"):
    done, parts = set(), []
    for root in (Path(baselines), Path(ts_fc)):
        paths = find_forecasts(root)
        if not paths:
            print(f"skip {root} (no forecast found)")
        for path in paths:
            for m in models_in(path):
                if m in done:
                    continue
                fc = read_model(path, m, dataset, split)
                if len(fc):
                    done.add(m)
                    parts.append(evaluate_forecast(fc, dataset, split=split))
    if not parts:
        raise FileNotFoundError("no forecast.parquet to compare")
    res = pd.concat(parts, ignore_index=True)
    res["source"] = res["model"].map(
        lambda m: "ts" if m.split("_seed")[0] in TS_MODELS else "baselines"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    team = res.rename(columns={"MAE": "mae", "RMSE": "rmse", "MAPE": "mape"})
    team = team[["source", "model", "dataset", "horizon_min", "mae", "rmse", "mape"]]
    team.to_csv(out_dir / "comparison.csv", index=False)
    res.to_csv(out_dir / "comparison_full.csv", index=False)
    seeds = seed_table(out_dir, dataset)
    if seeds is not None:
        seeds.to_csv(out_dir / "seeds.csv", index=False)

    mae = res.pivot_table(index=["source", "model"], columns="horizon_min", values="MAE")
    mae.columns = [f"MAE@{c}min" for c in mae.columns]
    pr = res.pivot_table(index=["source", "model"], columns="horizon_min", values="PR_AUC")
    pr.columns = [f"PR-AUC@{c}min" for c in pr.columns]
    table = pd.concat([mae, pr], axis=1).round(3)
    (out_dir / "comparison.md").write_text(
        f"# {dataset}: forecasts on the {split} split\n\n"
        f"Masked MAE in dataset speed units, and PR-AUC of congestion, at 15/30/45/60 min.\n\n"
        + table.to_markdown()
        + "\n"
    )
    return res, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="metr-la")
    ap.add_argument(
        "--baselines", default=None, help="file or folder, default outputs/baselines/<dataset>"
    )
    ap.add_argument("--ts", default=None, help="default outputs/ts/<dataset>/forecast.parquet")
    ap.add_argument("--out", default=None, help="default outputs/ts/<dataset>")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    res, table = build(
        a.dataset,
        Path(a.baselines or f"outputs/baselines/{a.dataset}"),
        Path(a.ts or f"outputs/ts/{a.dataset}/forecast.parquet"),
        Path(a.out or f"outputs/ts/{a.dataset}"),
        a.split,
    )
    pd.set_option("display.width", 200)
    print(table.to_string())


if __name__ == "__main__":
    main()
