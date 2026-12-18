"""Train YOLO26n / YOLO26s on UA-DETRAC (Part 2). Follows the slurm/train_template.sh contract.

    sbatch --job-name=cv_yolo26n --time=03:00:00 --cpus-per-task=8 --mem=32G \
        slurm/train_template.sh python -m cv.train --config configs/cv_yolo26n.yaml

    # smoke test on the debug slice (< 30 min): 5 % of the images, 2 epochs
    srun --gres=gpu:1g.20gb:1 --time=00:25:00 --cpus-per-task=8 --mem=32G \
        python -m cv.train --config configs/cv_yolo26n.yaml --epochs 2 --fraction 0.05 \
        --ckpt-dir /data/teams/team9/checkpoints/cv_smoke

* ``--ckpt-dir DIR``: ultralytics writes DIR/ultra/{weights,results.csv,plots}; after every save
  ``weights/last.pt`` is mirrored to DIR/last.pt (the template looks for it to add --resume).
* ``--resume``: continue DIR/ultra/weights/last.pt; exits 0 if DIR/done.json says training finished.
* At the end: DIR/best.pt, DIR/metrics.json (val + test mAP per class, speed) and DIR/done.json.
* MLflow: ultralytics logs every epoch to experiment ``part2-cv`` (MLFLOW_TRACKING_URI from the template).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import yaml

CLASSES = ("car", "bus", "van", "others")


def load_config(path: str | None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text()) if path else {}
    cfg.setdefault("train", {})
    return cfg


def expand(p: str) -> str:
    os.environ.setdefault("TEAM9_DATA", "data")
    return os.path.expandvars(os.path.expanduser(str(p)))


def evaluate(weights: Path, data: str, splits=("val", "test"), imgsz=None, device=None) -> dict:
    """mAP50 / mAP50-95 overall and per class + inference speed, on each split that exists."""
    from ultralytics import YOLO

    data_cfg = yaml.safe_load(Path(data).read_text())
    model = YOLO(str(weights))
    out = {}
    for sp in splits:
        if sp not in data_cfg:
            continue
        kw = {"data": data, "split": sp, "plots": False, "verbose": False}
        if imgsz:
            kw["imgsz"] = imgsz
        if device is not None:
            kw["device"] = device
        m = model.val(**kw)
        maps = [float(x) for x in m.box.maps]  # mAP50-95 per class
        out[sp] = {
            "mAP50": float(m.box.map50),
            "mAP50_95": float(m.box.map),
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
            "per_class_mAP50_95": {model.names[i]: maps[i] for i in range(len(maps))},
            "speed_ms": {k: round(float(v), 3) for k, v in m.speed.items()},
        }
        print(f"[cv.train] {sp}: mAP50={out[sp]['mAP50']:.3f} mAP50-95={out[sp]['mAP50_95']:.3f}")
    return out


def log_eval_to_mlflow(run_name: str, params: dict, metrics: dict):
    try:
        import mlflow  # noqa: F401

        from tools.mlflow_utils import start_run
    except ImportError:
        return
    flat = {}
    for sp, m in metrics.items():
        if not isinstance(m, dict) or "mAP50" not in m:  # skip "train" (the settings dict)
            continue
        for k in ("mAP50", "mAP50_95", "precision", "recall"):
            flat[f"{sp}_{k}"] = m[k]
        for c, v in m["per_class_mAP50_95"].items():
            flat[f"{sp}_mAP50_95_{c}"] = v
    try:  # MLflow is a nice-to-have: never lose a finished training run over it
        with start_run("part2-cv", run_name=f"{run_name}-eval", params=params):
            import mlflow

            mlflow.log_metrics(flat)
    except Exception as e:  # noqa: BLE001
        print(f"[cv.train] MLflow logging skipped: {e!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", default="configs/cv_yolo26n.yaml")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model", default=None, help="override, e.g. yolo26s.pt")
    ap.add_argument("--data", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--fraction", type=float, default=None, help="use a fraction of train images")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-eval", action="store_true", help="skip the final val/test evaluation")
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="evaluate <ckpt>/best.pt of a finished run and write metrics.json + done.json",
    )
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    run_name = cfg.get("run_name", Path(a.config).stem)
    ckpt = Path(a.ckpt_dir or Path("checkpoints") / run_name).resolve()
    ckpt.mkdir(parents=True, exist_ok=True)
    data = expand(a.data or cfg["data"])
    train_kw = dict(cfg["train"])
    for k in ("epochs", "fraction", "batch", "imgsz", "workers", "device"):
        if getattr(a, k) is not None:
            train_kw[k] = getattr(a, k)
    if "SLURM_CPUS_PER_TASK" in os.environ:  # never more dataloader workers than CPUs we got
        train_kw["workers"] = min(
            int(train_kw.get("workers", 8)), int(os.environ["SLURM_CPUS_PER_TASK"])
        )

    done = ckpt / "done.json"
    if a.eval_only:
        return finish(ckpt, run_name, a.model or cfg.get("model"), data, train_kw, None, a.device)
    if done.exists():
        print(f"[cv.train] {done} exists: training already finished.")
        if a.resume:
            return 0
        sys.exit("use another --ckpt-dir (or delete done.json) to train again")
    if not Path(data).exists():
        sys.exit(f"data.yaml not found: {data}  (run: python -m cv.detrac prepare ...)")

    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "part2-cv")
    os.environ.setdefault("MLFLOW_RUN", run_name)
    from ultralytics import YOLO

    last = ckpt / "ultra" / "weights" / "last.pt"

    def mirror_last(trainer):
        if Path(trainer.last).exists():
            shutil.copy2(trainer.last, ckpt / "last.pt")

    t0 = time.time()
    if last.exists():  # resume whenever possible: a resubmitted job must not restart from scratch
        print(f"[cv.train] resuming {last}")
        model = YOLO(str(last))
        model.add_callback("on_model_save", mirror_last)
        res_kw = {k: train_kw[k] for k in ("workers", "batch", "device") if k in train_kw}
        model.train(resume=True, data=data, **res_kw)
    else:
        model_name = a.model or cfg.get("model", "yolo26n.pt")
        print(f"[cv.train] new run {run_name}: {model_name} on {data} -> {ckpt}")
        model = YOLO(model_name)
        model.add_callback("on_model_save", mirror_last)
        model.train(data=data, project=str(ckpt), name="ultra", exist_ok=True, **train_kw)
    train_h = (time.time() - t0) / 3600

    if a.no_eval:
        train_kw = {**train_kw, "_no_eval": True}
    return finish(ckpt, run_name, a.model or cfg.get("model"), data, train_kw, train_h, None)


def finish(ckpt: Path, run_name, model_name, data, train_kw, train_h, device):
    """Copy best/last next to the run, evaluate on val + test, write metrics.json and done.json."""
    no_eval = train_kw.pop("_no_eval", False)
    best = ckpt / "ultra" / "weights" / "best.pt"
    last = ckpt / "ultra" / "weights" / "last.pt"
    if not best.exists():
        best = last
    if not best.exists():
        sys.exit(f"no weights in {ckpt / 'ultra' / 'weights'}")
    shutil.copy2(best, ckpt / "best.pt")
    if last.exists():
        shutil.copy2(last, ckpt / "last.pt")
    metrics = {"run_name": run_name, "model": model_name, "data": data, "train": train_kw}
    if train_h is not None:
        metrics["train_hours_this_job"] = round(train_h, 3)
    if not no_eval:
        dev = device if device is not None else train_kw.get("device")
        metrics.update(evaluate(ckpt / "best.pt", data, imgsz=train_kw.get("imgsz"), device=dev))
    (ckpt / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not no_eval:
        log_eval_to_mlflow(run_name, {"model": model_name, "imgsz": train_kw.get("imgsz"),
                                      "epochs": train_kw.get("epochs")}, metrics)  # fmt: skip
    (ckpt / "done.json").write_text(
        json.dumps({"finished": time.ctime(), "best": str(ckpt / "best.pt")})
    )
    print(f"[cv.train] done -> {ckpt / 'best.pt'}, {ckpt / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
