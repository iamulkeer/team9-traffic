"""Part 2 - Computer Vision (contract v1, see contracts/CONTRACTS.md sections 3-5 and cv/README.md).

    cv.infer_video(path, cam_cfg, out_dir) -> {"cv_obs", "annotated_video", "camera_config", ...}

Modules: detrac (UA-DETRAC -> YOLO), train (YOLO26n/s), infer (detect + track + count),
counting (tracks -> 60-s windows), geometry / calibrate (homography, lane ROIs),
mot_metrics / eval_tracking (MOTA, IDF1 for ByteTrack vs BoT-SORT).
"""

from __future__ import annotations


def infer_video(path: str, cam_cfg: dict | str, out_dir: str = "outputs/cv", **kwargs) -> dict:
    """Detect + track + count on one camera video.

    Returns {"cv_obs": <path to cv_obs.parquet>, "annotated_video": <path to .mp4>,
             "camera_config": <path to camera_config.yaml>, "tracks": ..., "summary": ...}.
    cv_obs.parquet: 60-s windows, columns as in contracts/CONTRACTS.md section 3.
    Raises FileNotFoundError (no video) / ImportError (no ultralytics): the pipeline then uses mocks.
    """
    from .infer import infer_video as _infer

    return _infer(path, cam_cfg, out_dir, **kwargs)
