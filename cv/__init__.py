"""Part 2 - Computer Vision. Implement `infer_video` here (contract v1, see contracts/CONTRACTS.md)."""

from __future__ import annotations


def infer_video(path: str, cam_cfg: dict | str, out_dir: str = "outputs/cv") -> dict:
    """Detect + track + count on one camera video.

    Returns {"cv_obs": <path to cv_obs.parquet>, "annotated_video": <path to .mp4>,
             "camera_config": <path to camera_config.yaml>}.
    cv_obs.parquet: 60-s windows, columns as in contracts/CONTRACTS.md section 3.
    """
    raise NotImplementedError("Part 2: cv.infer_video not implemented yet")
