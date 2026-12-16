"""Comparison table: Part 3 models vs. classical baselines, on the same test split.

python -m ts.report --dataset metr-la
-> outputs/ts/<dataset>/comparison.csv      team format: source, model, dataset, horizon_min, mae, rmse, mape
   outputs/ts/<dataset>/comparison_full.csv  + F1, AUROC, PR_AUC, Brier, precision_at_10
   outputs/ts/<dataset>/comparison.md        MAE by horizon, for the report
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from eval.forecast_io import read_forecast
from eval.forecast_metrics import evaluate_forecast

TS_MODELS = ("lstm", "gru", "transformer", "patchtst")


def build(dataset: str, baselines: Path, ts_fc: Path, out_dir: Path, split: str = "test"):
    frames = []
    for path in (baselines, ts_fc):
        if path.exists():
            frames.append(read_forecast(path))
        else:
            print(f"skip {path} (not found)")
    if not frames:
        raise FileNotFoundError("no forecast.parquet to compare")
    fc = pd.concat(frames, ignore_index=True)
    fc = fc[fc["dataset"] == dataset]
    res = evaluate_forecast(fc, dataset, split=split)
    res["source"] = res["model"].map(lambda m: "ts" if m in TS_MODELS else "baselines")

    out_dir.mkdir(parents=True, exist_ok=True)
    team = res.rename(columns={"MAE": "mae", "RMSE": "rmse", "MAPE": "mape"})
    team = team[["source", "model", "dataset", "horizon_min", "mae", "rmse", "mape"]]
    team.to_csv(out_dir / "comparison.csv", index=False)
    res.to_csv(out_dir / "comparison_full.csv", index=False)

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
        "--baselines", default=None, help="default outputs/baselines/<dataset>/forecast.parquet"
    )
    ap.add_argument("--ts", default=None, help="default outputs/ts/<dataset>/forecast.parquet")
    ap.add_argument("--out", default=None, help="default outputs/ts/<dataset>")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    res, table = build(
        a.dataset,
        Path(a.baselines or f"outputs/baselines/{a.dataset}/forecast.parquet"),
        Path(a.ts or f"outputs/ts/{a.dataset}/forecast.parquet"),
        Path(a.out or f"outputs/ts/{a.dataset}"),
        a.split,
    )
    pd.set_option("display.width", 200)
    print(table.to_string())


if __name__ == "__main__":
    main()
