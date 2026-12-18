"""Part 2 entry point: camera video -> detections -> tracks -> cv_obs.parquet + annotated video.

    python -m cv.infer --video data/videos/cam01.mp4 --camera-config configs/cameras/cam01.yaml
    python -m cv.infer --video .../MVI_40701 --camera-config ... --tracker botsort   # image folder

``infer_video`` is what ``pipeline/run_demo.py`` calls (contract v1). It raises FileNotFoundError
for a missing video and ImportError without ultralytics, so the pipeline falls back to the mocks.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import yaml

from .counting import CLASSES, TrafficCounter

HERE = Path(__file__).resolve().parent
TRACKERS = {"bytetrack": HERE / "trackers" / "bytetrack_traffic.yaml",
            "botsort": HERE / "trackers" / "botsort_traffic.yaml"}  # fmt: skip
# COCO-pretrained fallback (before our UA-DETRAC model exists): UA-DETRAC "others" = trucks etc.
COCO_TO_OURS = {"car": "car", "bus": "bus", "truck": "others", "motorcycle": "others"}
COLORS = {
    "car": (80, 200, 60),
    "bus": (0, 140, 255),
    "van": (230, 200, 0),
    "others": (200, 70, 220),
}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

# A track function gets one BGR frame and returns (xyxy [K,4], track_ids [K], class names [K], conf [K]).
TrackFn = Callable[[np.ndarray], tuple[np.ndarray, list, list, np.ndarray]]


# ------------------------------------------------------------------ config / weights
def load_cam_cfg(cam_cfg: dict | str | os.PathLike) -> dict:
    if isinstance(cam_cfg, dict):
        return dict(cam_cfg)
    return yaml.safe_load(Path(cam_cfg).read_text(encoding="utf-8"))


def team_root() -> Path:
    if os.environ.get("TEAM_ROOT"):
        return Path(os.environ["TEAM_ROOT"])
    if os.environ.get("TEAM9_DATA"):
        return Path(os.environ["TEAM9_DATA"]).parent
    return Path("/data/teams/team9")


def resolve_weights(weights: str | None, cam_cfg: dict) -> str:
    """Explicit > camera config > $TEAM9_CV_WEIGHTS > our trained models > COCO yolo26n.pt."""
    for w in (weights, cam_cfg.get("weights"), os.environ.get("TEAM9_CV_WEIGHTS")):
        if w:
            return str(w)
    for run in ("cv_yolo26s", "cv_yolo26n"):
        p = team_root() / "checkpoints" / run / "best.pt"
        if p.exists():
            return str(p)
    print("[cv] no UA-DETRAC weights found -> COCO yolo26n.pt (car/bus/truck/motorcycle mapped)")
    return "yolo26n.pt"


def class_mapping(names: dict[int, str]) -> dict[int, str]:
    """Model class id -> our class name, only for classes we keep."""
    ours = {i: n for i, n in names.items() if n in CLASSES}
    if len(ours) == len(CLASSES):  # trained on UA-DETRAC
        return ours
    return {i: COCO_TO_OURS[n] for i, n in names.items() if n in COCO_TO_OURS}


def tracker_cfg(name: str | None) -> str:
    name = name or "bytetrack"
    return str(TRACKERS.get(name, name))


def ultralytics_track_fn(
    weights: str, tracker: str, conf=0.1, iou=0.7, imgsz=None, device=None
) -> TrackFn:
    from ultralytics import YOLO  # ImportError -> pipeline mock fallback

    model = YOLO(weights)
    cmap = class_mapping(model.names)
    keep = sorted(cmap)
    kw = {"persist": True, "tracker": tracker, "conf": conf, "iou": iou, "classes": keep,
          "verbose": False}  # fmt: skip
    if imgsz:
        kw["imgsz"] = imgsz
    if device is not None:
        kw["device"] = device

    def fn(frame):
        b = model.track(frame, **kw)[0].boxes
        if b is None or b.id is None or len(b) == 0:
            return np.zeros((0, 4), np.float32), [], [], np.zeros(0, np.float32)
        cls = [cmap.get(int(c), "others") for c in b.cls.int().cpu().tolist()]
        return (b.xyxy.cpu().numpy(), b.id.int().cpu().tolist(), cls, b.conf.cpu().numpy())

    fn.weights, fn.names = weights, cmap
    return fn


# ------------------------------------------------------------------ video io
def open_frames(
    path: Path, fps_hint: float | None
) -> tuple[Iterator[np.ndarray], float, tuple, int]:
    """Video file or a folder of frames (UA-DETRAC MVI_xxxxx) -> (frames, fps, (w, h), n_frames)."""
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)
        if not files:
            raise FileNotFoundError(f"no images in {path}")
        h, w = cv2.imread(str(files[0])).shape[:2]
        return (cv2.imread(str(f)) for f in files), float(fps_hint or 25.0), (w, h), len(files)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_hint or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def gen():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        finally:
            cap.release()

    return gen(), float(fps), (w, h), n


# ------------------------------------------------------------------ drawing
def draw(frame, counter: TrafficCounter, xyxy, info, t_s: float, cam_id: str) -> np.ndarray:
    overlay = frame.copy()
    for poly in counter.rois.polys:
        cv2.fillPoly(overlay, [poly.astype(np.int32)], (0, 200, 255))
    frame = cv2.addWeighted(overlay, 0.18, frame, 0.82, 0)
    live = counter.live()
    for i, poly in enumerate(counter.rois.polys):
        p = poly.astype(np.int32)
        cv2.polylines(frame, [p], True, (0, 200, 255), 2)
        lid = counter.rois.lane_ids[i]
        x, y = p[:, 0, 0].min(), p[:, 0, 1].max() - 8
        cv2.putText(frame, f"{lid}: {live['lane_totals'][lid]}", (int(x), int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2)  # fmt: skip
    for box, d in zip(np.asarray(xyxy).reshape(-1, 4).astype(int), info, strict=True):
        col = COLORS.get(d["cls"], (255, 255, 255))
        th = 2 if d["lane"] else 1
        cv2.rectangle(frame, tuple(box[:2]), tuple(box[2:]), col, th)
        lab = f"#{d['track_id']} {d['cls']}"
        if d["speed_kmh"] is not None and d["lane"]:
            lab += f" {d['speed_kmh']:.0f}km/h"
        (tw, tht), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (box[0], box[1] - tht - 6), (box[0] + tw + 4, box[1]), col, -1)
        cv2.putText(frame, lab, (box[0] + 2, box[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1)  # fmt: skip
    spd = live["speed_kmh"]
    hud = [
        f"{cam_id}  t={t_s:6.1f}s",
        f"vehicles: {live['count_total']} total, {live['count_window']} this min",
        f"speed: {spd:.0f} km/h" if spd is not None else "speed: -",
    ]
    cv2.rectangle(frame, (8, 8), (330, 18 + 24 * len(hud)), (0, 0, 0), -1)
    for i, s in enumerate(hud):
        cv2.putText(frame, s, (16, 30 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return frame


# ------------------------------------------------------------------ main entry
def infer_video(path: str, cam_cfg: dict | str, out_dir: str = "outputs/cv", *, weights=None,
                tracker=None, track_fn: TrackFn | None = None, device=None, imgsz=None,
                conf=None, max_frames: int | None = None, save_video: bool = True) -> dict:  # fmt: skip
    """Detect + track + count on one camera video (contract v1).

    Returns {"cv_obs", "annotated_video", "camera_config", "tracks", "summary"} (paths).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    cfg = load_cam_cfg(cam_cfg)
    cid = str(cfg["camera_id"])
    out = Path(out_dir) / cid
    out.mkdir(parents=True, exist_ok=True)

    frames, fps, (w, h), n_frames = open_frames(path, cfg.get("fps"))
    if track_fn is None:
        track_fn = ultralytics_track_fn(
            resolve_weights(weights, cfg),
            tracker_cfg(tracker or cfg.get("tracker")),
            conf=conf if conf is not None else cfg.get("conf", 0.1),
            imgsz=imgsz or cfg.get("imgsz"),
            device=device,
        )
    counter = TrafficCounter(cfg, fps)
    video_path = out / "annotated.mp4"
    vw = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if save_video else None  # fmt: skip

    t_start, n = time.time(), 0
    for i, frame in enumerate(frames):
        if max_frames is not None and i >= max_frames:
            break
        xyxy, ids, cls, cf = track_fn(frame)
        info = counter.update(i, xyxy, ids, cls, cf)
        if vw is not None:
            vw.write(draw(frame, counter, xyxy, info, i / fps, cid))
        n += 1
        if n % 500 == 0:
            print(
                f"[cv] {cid}: {n}/{n_frames or '?'} frames, {n / (time.time() - t_start):.1f} fps"
            )
    if vw is not None:
        vw.release()
    if n == 0:
        raise FileNotFoundError(f"no frames read from {path}")
    dt = time.time() - t_start

    obs = counter.finalize()
    obs.to_parquet(out / "cv_obs.parquet", index=False)
    counter.tracks_frame().to_parquet(out / "tracks.parquet", index=False)
    cfg_out = {**cfg, "fps": fps, "image_size": [w, h], "video": str(path)}
    (out / "camera_config.yaml").write_text(
        yaml.safe_dump(cfg_out, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    allw = obs[obs["lane_id"] == "all"]
    summary = {
        "camera_id": cid, "video": str(path), "frames": n, "fps": fps, "proc_fps": round(n / dt, 2),
        "weights": getattr(track_fn, "weights", "custom"), "tracker": tracker or cfg.get("tracker", "bytetrack"),
        "windows": int(len(allw)), "vehicles": int(counter.total_all),
        "mean_speed_kmh": round(float(allw["speed_kmh"].mean()), 2) if len(allw) else None,
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[cv] {cid}: {n} frames in {dt:.0f}s ({summary['proc_fps']} fps), "
          f"{counter.total_all} vehicles, {len(allw)} windows -> {out}")  # fmt: skip
    return {
        "cv_obs": str(out / "cv_obs.parquet"),
        "annotated_video": str(video_path) if vw is not None else None,
        "camera_config": str(out / "camera_config.yaml"),
        "tracks": str(out / "tracks.parquet"),
        "summary": str(out / "summary.json"),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--video", required=True, help="video file or folder of frames")
    ap.add_argument("--camera-config", required=True)
    ap.add_argument("--out", default="outputs/cv")
    ap.add_argument("--weights", default=None, help="default: our best.pt, else COCO yolo26n.pt")
    ap.add_argument("--tracker", default=None, help="bytetrack | botsort | path/to/tracker.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    r = infer_video(a.video, a.camera_config, a.out, weights=a.weights, tracker=a.tracker,
                    device=a.device, imgsz=a.imgsz, conf=a.conf, max_frames=a.max_frames,
                    save_video=not a.no_video)  # fmt: skip
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
