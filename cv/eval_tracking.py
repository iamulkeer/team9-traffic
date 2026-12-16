"""Compare detectors x trackers on UA-DETRAC val/test sequences (all frames, 25 fps).

    python -m cv.eval_tracking --mot $TEAM9_DATA/detrac_yolo/mot/val \
        --weights $TEAM_ROOT/checkpoints/cv_yolo26n/best.pt $TEAM_ROOT/checkpoints/cv_yolo26s/best.pt \
        --trackers bytetrack botsort --out outputs/cv/tracking

GPU work: run it through srun/sbatch (slurm/train_template.sh is not needed, it does not train):
    sbatch --job-name=cv_track_eval --gres=gpu:2g.20gb:1 --time=02:00:00 --cpus-per-task=8 \
        --mem=32G --output=logs/%x-%j.out --wrap "python -m cv.eval_tracking ..."

Writes <out>/per_sequence.csv, <out>/summary.csv and <out>/summary.md (MOTA, IDF1, IDSW, MT, ML, FPS),
class-agnostic as in the UA-DETRAC MOT protocol, IoU >= 0.5, ignored regions excluded.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .detrac import load_mot
from .infer import tracker_cfg, ultralytics_track_fn
from .mot_metrics import combine, evaluate_sequence

COLS = ["MOTA", "IDF1", "MOTP", "IDSW", "FP", "FN", "MT", "ML", "Recall", "Precision", "n_gt_ids",
        "n_pred_ids"]  # fmt: skip


def run_sequence(track_fn, img_dir: Path, max_frames=None) -> tuple[np.ndarray, float]:
    files = sorted(img_dir.glob("img*.jpg"))[:max_frames]
    rows, t0 = [], time.time()
    for f in files:
        num = int(f.stem[3:])
        xyxy, ids, cls, conf = track_fn(cv2.imread(str(f)))
        for b, i, c in zip(np.asarray(xyxy).reshape(-1, 4), ids, conf, strict=True):
            rows.append([num, i, b[0], b[1], b[2] - b[0], b[3] - b[1], c])
    fps = len(files) / max(time.time() - t0, 1e-9)
    return (np.array(rows, float) if rows else np.zeros((0, 7))), fps


def evaluate(mot_dir: Path, weights: list[str], trackers: list[str], out: Path, max_seqs=None,
             max_frames=None, device=None, imgsz=None) -> pd.DataFrame:  # fmt: skip
    seqs = sorted(mot_dir.glob("MVI_*.json"))[:max_seqs]
    if not seqs:
        raise FileNotFoundError(f"no MVI_*.json in {mot_dir} (python -m cv.detrac prepare ...)")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for w in weights:
        wname = Path(w).parent.name if Path(w).name == "best.pt" else Path(w).stem
        for trk in trackers:
            for sj in seqs:
                meta = json.loads(sj.read_text())
                gt = load_mot(sj.with_suffix(".txt"))
                if max_frames:
                    gt = gt[gt[:, 0] <= max_frames]
                fn = ultralytics_track_fn(
                    w, tracker_cfg(trk), device=device, imgsz=imgsz
                )  # fresh tracker
                pred, fps = run_sequence(fn, Path(meta["img_dir"]), max_frames)
                pd_dir = out / "pred" / f"{wname}_{trk}"
                pd_dir.mkdir(parents=True, exist_ok=True)
                np.savetxt(pd_dir / f"{sj.stem}.txt", pred, fmt="%.2f", delimiter=",")
                r = evaluate_sequence(gt, pred, meta["ignore"])
                rows.append({"detector": wname, "tracker": trk, "seq": sj.stem, "fps": fps, **r})
                print(f"[track] {wname:<12} {trk:<10} {sj.stem}  MOTA={r['MOTA']:.3f} "
                      f"IDF1={r['IDF1']:.3f} IDSW={r['IDSW']} fps={fps:.1f}")  # fmt: skip
    per = pd.DataFrame(rows)
    per.to_csv(out / "per_sequence.csv", index=False)
    summ = []
    for (d, t), g in per.groupby(["detector", "tracker"], sort=False):
        c = combine(g.to_dict("records"))
        summ.append({"detector": d, "tracker": t, **{k: c[k] for k in COLS},
                     "fps": float(g["fps"].mean()), "sequences": len(g)})  # fmt: skip
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "summary.csv", index=False)
    md = summary.copy()
    for k in ("MOTA", "IDF1", "MOTP", "Recall", "Precision"):
        md[k] = (md[k] * 100).round(1)
    md["fps"] = md["fps"].round(1)
    (out / "summary.md").write_text(
        md.to_markdown(index=False) if _has_tabulate() else md.to_string(index=False)
    )
    print(md.to_string(index=False))
    return summary


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401

        return True
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mot", required=True, type=Path, help="<detrac_yolo>/mot/val or /mot/test")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--trackers", nargs="+", default=["bytetrack", "botsort"])
    ap.add_argument("--out", type=Path, default=Path("outputs/cv/tracking"))
    ap.add_argument("--max-seqs", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--imgsz", type=int, default=960)
    a = ap.parse_args()
    evaluate(a.mot, a.weights, a.trackers, a.out, a.max_seqs, a.max_frames, a.device, a.imgsz)


if __name__ == "__main__":
    main()
