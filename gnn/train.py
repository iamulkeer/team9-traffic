"""Train / evaluate STGCN or Graph WaveNet on a team dataset.

    python -m gnn.train --config configs/gnn/gwnet_metr-la.yaml                 # full run
    python -m gnn.train --config ... --resume                                  # continue from last.pt
    python -m gnn.train --config ... --overfit-batch                           # sanity: MAE -> ~0
    python -m gnn.train --config ... --max-epochs 1 --ckpt-dir /tmp/timing     # timing / memory
    python -m gnn.train --config ... --eval-only                               # re-score best.pt
    # server (Slurm template passes --ckpt-dir and --resume itself):
    CKPT_DIR=/data/teams/team9/checkpoints/gnn/metr-la/gwnet sbatch --job-name=gwnet_metr \
        --time=03:00:00 slurm/train_template.sh python -m gnn.train --config configs/gnn/gwnet_metr-la.yaml

Run folder (--ckpt-dir, default $GNN_CKPT_ROOT/<dataset>/<model>): config.yaml, run.json, log.csv,
last.pt (every epoch), best.pt, pred_{val,test}.npz (float16 [S,12,N] + origins), metrics.csv
(shared eval.evaluate_arrays, 15/30/45/60 min).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from data_etl.dataset import load
from eval import evaluate_arrays

from . import graph
from .data import WindowBatcher, run_dir, scaler_from_dataset
from .models.gwnet import GraphWaveNet
from .models.stgcn import STGCN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict, adj: np.ndarray, device="cpu") -> torch.nn.Module:
    name, args = cfg["model"], dict(cfg.get("model_args") or {})
    in_dim = len(cfg.get("features", ["speed", "tod"]))
    if name == "stgcn":
        ks = args.pop("ks", 3)
        cheb = torch.from_numpy(graph.cheb_polynomials(graph.scaled_laplacian(adj), ks))
        if "blocks" in args:
            args["blocks"] = tuple(tuple(b) for b in args["blocks"])
        return STGCN(cheb, in_dim=in_dim, **args).to(device)
    if name == "gwnet":
        sup = [torch.from_numpy(s) for s in graph.gwnet_supports(adj)]
        return GraphWaveNet(sup, adj.shape[0], in_dim=in_dim, **args).to(device)
    raise ValueError(f"unknown model {name}")


def save_atomic(obj, path: Path) -> None:
    """Write to a temp file, then rename: a crash or power loss never leaves a broken checkpoint."""
    tmp = Path(path).with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def masked_mae_loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Training loss: MAE over observed targets (speed 0 = missing)."""
    mask = (y != 0).float()
    return (torch.abs(pred - y) * mask).sum() / mask.sum().clamp_min(1.0)


def unscale(out: torch.Tensor, scaler: dict) -> torch.Tensor:
    mean, std = scaler["speed"]
    return out * std + mean


@torch.no_grad()
def predict(model, batcher: WindowBatcher, origins, scaler, bs: int) -> tuple[np.ndarray, ...]:
    model.eval()
    preds, ys = [], []
    for x, y in batcher.iterate(origins, bs):
        preds.append(unscale(model(x).float(), scaler).cpu())
        ys.append(y.cpu())
    return torch.cat(preds).numpy(), torch.cat(ys).numpy()


def val_mae(pred: np.ndarray, y: np.ndarray) -> float:
    m = y != 0
    return float(np.abs(pred[m] - y[m]).mean())


def _mlflow(enabled: bool, name: str, params: dict):
    if not enabled:
        return contextlib.nullcontext(None)
    try:
        from tools.mlflow_utils import start_run

        return start_run("part4-gnn", run_name=name, params=params)
    except ImportError:
        print("mlflow not installed: skipping MLflow logging", flush=True)
        return contextlib.nullcontext(None)


def final_eval(model, batcher, ds, run, rdir: Path, bs: int, device) -> pd.DataFrame:
    """Score best.pt on val and test with the shared metrics, save predictions."""
    ck = torch.load(rdir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    frames = []
    for split in ("val", "test"):
        origins = ds.origins(split)
        pred, y = predict(model, batcher, origins, run["scaler"], bs)
        np.savez_compressed(
            rdir / f"pred_{split}.npz", pred=pred.astype(np.float16), origins=origins
        )
        res = evaluate_arrays(y, pred)
        res.insert(0, "split", split)
        frames.append(res)
    res = pd.concat(frames, ignore_index=True)
    res.insert(0, "model", run["model"])
    res.insert(1, "dataset", run["dataset"])
    res.to_csv(rdir / "metrics.csv", index=False)
    run["best_epoch"] = int(ck["epoch"])
    (rdir / "run.json").write_text(json.dumps(run, indent=1))
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", help="override the config's dataset")
    ap.add_argument("--ckpt-dir", help="run folder (default $GNN_CKPT_ROOT/<dataset>/<model>)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--overfit-batch", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="re-score best.pt, no training")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--throttle",
        type=float,
        default=0.0,
        help="sleep this many times each batch's compute time (1.0 = GPU ~50%% busy) to keep a "
        "laptop cool; 0 = full speed (server)",
    )
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 2)))
    ap.add_argument(
        "--mlflow", action="store_true", help="log to MLflow (on if MLFLOW_TRACKING_URI)"
    )
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.dataset:
        cfg["dataset"] = args.dataset
    cfg.setdefault("features", ["speed", "tod"])
    tr = cfg["train"]
    if args.max_epochs:
        tr["max_epochs"] = args.max_epochs
    rdir = Path(args.ckpt_dir) if args.ckpt_dir else run_dir(cfg["dataset"], cfg["model"])
    rdir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(tr.get("seed", 42))

    ds = load(cfg["dataset"])
    for f in cfg["features"]:
        if f not in ds.meta["feature_names"]:
            raise ValueError(f"feature {f!r} not in {cfg['dataset']} ({ds.meta['feature_names']})")
    # run.json pins the scaler used at training time, so a resumed / re-scored run never changes it
    if (rdir / "run.json").exists() and (args.resume or args.eval_only):
        run = json.loads((rdir / "run.json").read_text())
    else:
        run = {
            "model": cfg["model"],
            "dataset": cfg["dataset"],
            "features": cfg["features"],
            "scaler": scaler_from_dataset(ds),
            "n_sensors": int(ds.X.shape[1]),
            "contract_version": ds.meta.get("contract_version"),
        }
    batcher = WindowBatcher(ds, run["features"], run["scaler"], device)
    model = build_model(cfg, ds.adj, device)
    run["params"] = sum(p.numel() for p in model.parameters())
    bs = tr["batch_size"]
    origins = {s: ds.origins(s) for s in ("train", "val", "test")}
    print(
        f"{cfg['model']} on {cfg['dataset']}  params={run['params']:,}  device={device}  "
        f"origins train/val/test={len(origins['train'])}/{len(origins['val'])}/"
        f"{len(origins['test'])}  run dir={rdir}",
        flush=True,
    )

    if args.eval_only:
        res = final_eval(model, batcher, ds, run, rdir, bs * 2, device)
        print(res.round(3).to_string(index=False))
        return

    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr.get("weight_decay", 0))
    sched = (
        torch.optim.lr_scheduler.StepLR(opt, tr["lr_step"], tr.get("lr_gamma", 0.5))
        if tr.get("lr_step")
        else None
    )

    if args.overfit_batch:
        x, y = batcher.get(origins["train"][:bs])
        model.train()
        for step in range(1000):
            opt.zero_grad()
            loss = masked_mae_loss(unscale(model(x), run["scaler"]), y)
            loss.backward()
            opt.step()
            if step % 200 == 0 or step == 999:
                print(f"  step {step:3d}  train MAE {loss.item():.3f}", flush=True)
        return

    start, best_val, best_epoch, bad = 0, float("inf"), -1, 0
    rng = np.random.default_rng(tr.get("seed", 42))
    if args.resume and (rdir / "last.pt").exists():
        ck = torch.load(rdir / "last.pt", map_location=device, weights_only=False)
        if ck.get("done"):
            print(f"{rdir}: training already finished, nothing to resume", flush=True)
            return
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched and ck.get("sched"):
            sched.load_state_dict(ck["sched"])
        start, best_val, best_epoch, bad = (
            ck["epoch"] + 1,
            ck["best_val"],
            ck["best_epoch"],
            ck["bad"],
        )
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        print(f"resumed at epoch {start} (best val MAE {best_val:.4f} @ {best_epoch})", flush=True)
    (rdir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (rdir / "run.json").write_text(json.dumps(run, indent=1))

    log_path = rdir / "log.csv"
    new_log = not (args.resume and log_path.exists())
    log_f = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["epoch", "train_mae", "val_mae", "lr", "epoch_s", "peak_mem_gb"])

    use_mlflow = args.mlflow or bool(os.environ.get("MLFLOW_TRACKING_URI"))
    params = {
        "model": cfg["model"],
        "dataset": cfg["dataset"],
        **tr,
        **(cfg.get("model_args") or {}),
    }
    with _mlflow(use_mlflow, f"{cfg['model']}_{cfg['dataset']}", params) as mlrun:
        epoch = start - 1
        for epoch in range(start, tr["max_epochs"]):
            model.train()
            t0 = time.time()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            tot, nb = 0.0, 0
            for x, y in batcher.iterate(origins["train"], bs, shuffle=True, rng=rng):
                tb = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss = masked_mae_loss(unscale(model(x), run["scaler"]), y)
                loss.backward()
                if tr.get("clip"):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), tr["clip"])
                opt.step()
                tot += loss.item()  # waits for the GPU, so the timing below is real compute
                if args.throttle > 0:
                    time.sleep(args.throttle * (time.perf_counter() - tb))
                nb += 1
            if sched:
                sched.step()
            v = val_mae(*predict(model, batcher, origins["val"], run["scaler"], bs * 2))
            dt = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            improved = v < best_val - 1e-4
            if improved:
                best_val, best_epoch, bad = v, epoch, 0
                save_atomic(
                    {"model": model.state_dict(), "epoch": epoch, "val_mae": v}, rdir / "best.pt"
                )
            else:
                bad += 1
            lr = opt.param_groups[0]["lr"]
            log.writerow([epoch, f"{tot / nb:.4f}", f"{v:.4f}", lr, f"{dt:.1f}", f"{mem:.2f}"])
            log_f.flush()
            state = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict() if sched else None,
                "epoch": epoch,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "bad": bad,
                "rng": copy.deepcopy(rng.bit_generator.state),
                "torch_rng": torch.get_rng_state(),
            }
            save_atomic(state, rdir / "last.pt")
            if mlrun is not None:
                import mlflow

                mlflow.log_metrics({"train_mae": tot / nb, "val_mae": v}, step=epoch)
            print(
                f"epoch {epoch:3d}  train MAE {tot / nb:.4f}  val MAE {v:.4f}"
                f"{' *' if improved else ''}  {dt:.0f}s  peak {mem:.2f} GB",
                flush=True,
            )
            if bad >= tr.get("patience", 10**9):
                print(f"early stop: no val improvement for {bad} epochs", flush=True)
                break
        log_f.close()

        res = final_eval(model, batcher, ds, run, rdir, bs * 2, device)
        ck = torch.load(rdir / "last.pt", map_location="cpu", weights_only=False)
        ck["done"] = True
        save_atomic(ck, rdir / "last.pt")
        if mlrun is not None:
            from eval.forecast_metrics import log_to_mlflow

            log_to_mlflow(res[res["split"] == "test"])
    print(res[res["split"] == "test"].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
