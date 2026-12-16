"""Run HA / SARIMA / LightGBM on a dataset, write forecast.parquet + metrics via eval/.

    python -m baselines.run_baselines --dataset metr-la
    python -m baselines.run_baselines --dataset pems-bay --models ha,lightgbm
    python -m baselines.run_baselines --dataset mock-la --out outputs/baselines/mock-la

Outputs (default outputs/baselines/<dataset>/):
    forecast.parquet   all models, contract v1
    metrics.csv        model x horizon: MAE, RMSE, MAPE, F1, AUROC
    table.md           MAE/RMSE/MAPE at 15/30/45/60 for the report
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_etl.dataset import load
from eval.forecast_io import arrays_to_frame
from eval.forecast_metrics import HORIZONS, evaluate_forecast, speed_to_pcong, summary_table

from .models import MODELS


def run(
    dataset: str,
    models=("persistence", "ha", "sarima", "lightgbm"),
    out=None,
    split="test",
    mlflow=False,
):
    ds = load(dataset, mmap=False)
    out = Path(out or f"outputs/baselines/{ds.meta['name']}")
    out.mkdir(parents=True, exist_ok=True)
    origins = ds.origins(split)
    frames, timing = [], {}
    for name in models:
        t0 = time.time()
        m = MODELS[name]().fit(ds)
        y = m.predict(origins, HORIZONS)
        timing[name] = round(time.time() - t0, 1)
        p = m.predict_proba(origins, HORIZONS) if hasattr(m, "predict_proba") else None
        if p is None or np.isnan(p).all():
            p = speed_to_pcong(y, ds.congestion["threshold"], ds.congestion["freeflow"])
        frames.append(
            arrays_to_frame(
                y,
                ds.issue_times(origins),
                ds.sensor_ids,
                name,
                ds.meta["name"],
                split,
                HORIZONS,
                p_congested=p,
            )
        )
        print(f"[{name}] done in {timing[name]}s")
    fc = pd.concat(frames, ignore_index=True)
    fc.to_parquet(out / "forecast.parquet", index=False)

    res = evaluate_forecast(fc, dataset, split)
    res["fit_predict_s"] = res["model"].map(timing)
    res.to_csv(out / "metrics.csv", index=False)
    tables = [summary_table(res, k) for k in ("MAE", "RMSE", "MAPE", "F1")]
    table = pd.concat(tables, axis=1)
    (out / "table.md").write_text(
        f"# Baselines on {ds.meta['name']} ({split}, units: {ds.meta['speed_unit']})\n\n"
        + table.to_markdown()
        + "\n"
    )
    print(table.to_string())

    if mlflow:
        import mlflow as mf

        mf.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
        mf.set_experiment("part1-baselines")
        for name, g in res.groupby("model"):
            with mf.start_run(run_name=f"{name}-{ds.meta['name']}"):
                mf.log_params({"model": name, "dataset": ds.meta["name"], "split": split})
                for _, r in g.iterrows():
                    for k in (
                        "MAE",
                        "RMSE",
                        "MAPE",
                        "F1",
                        "AUROC",
                        "PR_AUC",
                        "Brier",
                        "precision_at_10",
                    ):
                        if pd.notna(r[k]):
                            mf.log_metric(f"{k}_{int(r['horizon_min'])}min", float(r[k]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", default="persistence,ha,sarima,lightgbm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--mlflow", action="store_true")
    a = ap.parse_args()
    np.seterr(all="ignore")
    run(a.dataset, a.models.split(","), a.out, a.split, a.mlflow)


if __name__ == "__main__":
    main()
