"""Train one Part 3 forecaster and write its test forecasts in contract v1.

    python -m ts.train --dataset metr-la --model lstm --ckpt-dir checkpoints/ts/metr-la/lstm
    python -m ts.train --dataset metr-la --model patchtst --epochs 3 --max-batches 20   # smoke

Protocol
    * chronological split from splits.json; origins from ds.origins(split)
    * input 12 steps (1 h), target 12 steps (5..60 min); evaluated at 15/30/45/60 min
    * loss = masked L1 on standardised speed (zeros = missing, excluded)
        + lam * BCE on congestion labels (labels -1 excluded); p_congested = sigmoid(logit)
    * AdamW, 1 epoch warm-up then cosine decay over --epochs
    * model selection: validation masked MAE (mph / km/h), early stopping on patience
    * checkpoints: <ckpt-dir>/last.pt every epoch (resume with --resume), <ckpt-dir>/best.pt

Outputs (default outputs/ts/<dataset>/)
    forecast.parquet   val + test forecasts of this model, merged with other ts models already there
    metrics_<model>.csv  test metrics (MAE/RMSE/MAPE, F1, PR_AUC, Brier, precision_at_10)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from eval.forecast_io import arrays_to_frame, write_forecast
from eval.forecast_metrics import congestion_metrics, evaluate_arrays, masked_mae

from .data import Prepared
from .models import KINDS, Forecaster

HORIZON_STEPS = (3, 6, 9, 12)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def lr_at(step: int, steps_per_epoch: int, epochs: int, base: float) -> float:
    """One epoch of linear warm-up, then cosine decay to 1 % of the base rate.

    Depends only on the step number, so --resume needs no scheduler state.
    """
    warm, total = steps_per_epoch, steps_per_epoch * epochs
    if step < warm:
        return base * (step + 1) / warm
    frac = min(1.0, (step - warm) / max(1, total - warm))
    return float(base * (0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * frac))))


@torch.no_grad()
def predict_origins(model: nn.Module, prep: Prepared, origins, bs: int = 256):
    """-> speed [S,12,N] (dataset units) and p_congested [S,12,N] for the given origins."""
    model.eval()
    origins = np.asarray(origins)
    sp_all, p_all = [], []
    for i in range(0, len(origins), bs):
        x, _, _ = prep.batch(origins[i : i + bs])
        sp, lg = model(x)
        sp_all.append(sp.float().cpu().numpy())
        p_all.append(torch.sigmoid(lg.float()).cpu().numpy())
    if not sp_all:
        shape = (0, 12, prep.N)
        return np.empty(shape, np.float32), np.empty(shape, np.float32)
    y = np.concatenate(sp_all) * prep.speed_std + prep.speed_mean
    return y.astype(np.float32), np.concatenate(p_all).astype(np.float32)


def step_loss(sp, lg, speed_raw, lab, mean, std, lam):
    """Masked L1 on standardised speed + lam * masked BCE on congestion."""
    ys = (speed_raw - mean) / std
    m = (speed_raw > 0).float()
    l_speed = ((sp - ys).abs() * m).sum() / m.sum().clamp(min=1.0)
    lm = (lab >= 0).float()
    bce = F.binary_cross_entropy_with_logits(lg, (lab == 1).float(), reduction="none")
    l_cong = (bce * lm).sum() / lm.sum().clamp(min=1.0)
    return l_speed + lam * l_cong, l_speed.item(), l_cong.item()


def merge_forecast(path: Path, new: pd.DataFrame, model: str) -> None:
    """Replace this model's rows in forecast.parquet, keep the other models' rows.

    Streams row groups: four models on PEMS-BAY are ~80 M rows, too many for pandas.
    """
    tmp = path.with_name(path.stem + ".new.parquet")
    write_forecast(new, tmp)
    if path.exists():
        merged = path.with_name(path.stem + ".merged.parquet")
        src, add = pq.ParquetFile(path), pq.ParquetFile(tmp)
        schema = add.schema_arrow
        with pq.ParquetWriter(merged, schema) as w:
            for f, drop_old in ((src, True), (add, False)):
                for i in range(f.num_row_groups):
                    t = f.read_row_group(i)
                    if drop_old:
                        t = t.filter(pc.not_equal(t["model"], model))
                    if t.num_rows:
                        w.write_table(t.select(schema.names).cast(schema))
        tmp.unlink()
        tmp = merged
    tmp.replace(path)


def train(a) -> dict:
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = pick_device(a.device)
    prep = Prepared(a.dataset, device)
    run = a.model + (f"_seed{a.seed}" if a.seed else "")  # contract v1 suffix
    ckpt_dir = Path(a.ckpt_dir or f"checkpoints/ts/{prep.name}/{run}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out = Path(a.out or f"outputs/ts/{prep.name}")
    out.mkdir(parents=True, exist_ok=True)

    tr = prep.ds.origins("train")
    va = prep.ds.origins("val")
    te = prep.ds.origins("test")
    print(
        f"[{run}] {prep.name} N={prep.N} C={prep.n_feat} device={device} "
        f"train={len(tr)} val={len(va)} test={len(te)}",
        flush=True,
    )

    model = Forecaster(
        a.model, prep.n_feat, prep.N, d=a.d, layers=a.layers, heads=a.heads,
        dropout=a.dropout, emb=a.emb, patch_len=a.patch_len,
    ).to(device)  # fmt: skip
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    print(f"  params {sum(p.numel() for p in model.parameters()):,}", flush=True)

    start, best, bad, history = 0, float("inf"), 0, []
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    if a.resume and last_path.exists():
        st = torch.load(last_path, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, best, bad = st["epoch"], st["best"], st["bad"]
        history = st.get("history", [])
        print(f"  resumed from epoch {start} (best val MAE {best:.3f})", flush=True)

    n_batches = -(-len(tr) // a.batch)
    if a.max_batches:
        n_batches = min(n_batches, a.max_batches)
    for ep in range(start, a.epochs):
        if bad >= a.patience:
            print(f"  early stop (no val improvement for {a.patience} epochs)", flush=True)
            break
        t0 = time.time()
        model.train()
        perm = np.random.default_rng([a.seed, ep]).permutation(tr)
        tot, tot_sp, tot_cg, n_b = 0.0, 0.0, 0.0, 0
        for bi, i in enumerate(range(0, len(perm), a.batch)):
            if a.max_batches and bi >= a.max_batches:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * n_batches + bi, n_batches, a.epochs, a.lr)
            x, y_raw, lab = prep.batch(perm[i : i + a.batch])
            sp, lg = model(x)
            loss, l_sp, l_cg = step_loss(sp, lg, y_raw, lab, prep.speed_mean, prep.speed_std, a.lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            tot_sp += l_sp
            tot_cg += l_cg
            n_b += 1

        vt, vl = prep.targets_np(va)
        vy, vp = predict_origins(model, prep, va)
        val_mae = masked_mae(vy, vt)
        hs = [h - 1 for h in HORIZON_STEPS]
        cm = congestion_metrics(vl[:, hs], vp[:, hs])
        history.append({"epoch": ep + 1, "train_loss": tot / max(n_b, 1),
                        "train_speed_loss": tot_sp / max(n_b, 1),
                        "train_cong_loss": tot_cg / max(n_b, 1),
                        "val_MAE": val_mae, "val_PR_AUC": cm["PR_AUC"],
                        "seconds": time.time() - t0})  # fmt: skip
        improved = val_mae < best
        if improved:
            best, bad = val_mae, 0
            torch.save({"model": model.state_dict(), "cfg": model.config()}, best_path)
        else:
            bad += 1
        torch.save(
            {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1,
             "best": best, "bad": bad, "history": history, "cfg": model.config()},
            last_path,
        )  # fmt: skip
        print(
            f"  epoch {ep + 1:3d}/{a.epochs}  train {tot / max(n_b, 1):.4f}  "
            f"val MAE {val_mae:.3f}  val PR-AUC {cm['PR_AUC']:.3f}  "
            f"{'*' if improved else ' '}  {time.time() - t0:.0f}s",
            flush=True,
        )

    # ---- final forecasts from the best checkpoint
    if best_path.exists():
        st = torch.load(best_path, map_location=device)
        model.load_state_dict(st["model"])
    preds = {sp: predict_origins(model, prep, o) for sp, o in (("val", va), ("test", te))}
    yt, lt = prep.targets_np(te)
    res = evaluate_arrays(yt, preds["test"][0], lt, preds["test"][1], HORIZON_STEPS)
    res.insert(0, "model", run)
    res.insert(1, "dataset", prep.name)
    res.to_csv(out / f"metrics_{run}.csv", index=False)
    if not a.no_forecast:
        frames = [
            arrays_to_frame(
                preds[sp][0],
                prep.ds.issue_times(o),
                prep.ds.sensor_ids,
                run,
                prep.name,
                sp,
                HORIZON_STEPS,
                p_congested=preds[sp][1],
            )
            for sp, o in (("val", va), ("test", te))
        ]
        merge_forecast(out / "forecast.parquet", pd.concat(frames, ignore_index=True), run)
    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=1))
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False), flush=True)
    print(f"wrote {out}/metrics_{run}.csv", flush=True)
    return {"metrics": res, "history": history}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Train a Part 3 forecaster (LSTM/GRU/Transformer/PatchTST)"
    )
    ap.add_argument("--dataset", default="metr-la")
    ap.add_argument("--model", required=True, choices=KINDS)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64, help="origins per batch (x N sensors)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--emb", type=int, default=8)
    ap.add_argument("--patch-len", type=int, default=4)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the congestion BCE loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-batches", type=int, default=None, help="smoke tests only")
    ap.add_argument(
        "--no-forecast", action="store_true", help="metrics only (extra seeds), no forecast.parquet"
    )
    ap.add_argument("--mlflow", action="store_true")
    a = ap.parse_args(argv)

    result = train(a)
    if a.mlflow:
        from eval.forecast_metrics import log_to_mlflow
        from tools.mlflow_utils import start_run

        with start_run(f"part3-ts-{a.dataset}", run_name=a.model, params=vars(a)):
            log_to_mlflow(result["metrics"])


if __name__ == "__main__":
    main()
