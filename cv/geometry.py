"""Image <-> road-plane geometry for one camera (contract v1, camera_config.yaml).

* ``homography`` (3x3) maps pixels -> metres on the road plane.
* every ROI is one lane: ``{lane_id, polygon [[x, y], ...] in pixels, length_m}``.
* a vehicle's road position is the bottom-centre of its box (where the tyres touch the road).
"""

from __future__ import annotations

import cv2
import numpy as np

LANE_WIDTH_M = 3.5


def ground_points(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box [K, 4] -> [K, 2] pixels."""
    xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)


def to_metres(pts_px: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Pixels [K, 2] -> road-plane metres [K, 2] with homography H (pixel -> metre)."""
    pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def homography_from_points(pixels, metres) -> np.ndarray:
    """4 (or more) pixel points and their road-plane coordinates in metres -> H (pixel -> metre)."""
    src = np.asarray(pixels, dtype=np.float32).reshape(-1, 2)
    dst = np.asarray(metres, dtype=np.float32).reshape(-1, 2)
    if len(src) == 4:
        return cv2.getPerspectiveTransform(src, dst).astype(np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    return H


class LaneROIs:
    """Point-in-polygon lane assignment for the ROIs of one camera."""

    def __init__(self, rois: list[dict]):
        self.lane_ids = [str(r["lane_id"]) for r in rois]
        self.length_m = np.array([float(r.get("length_m", 60.0)) for r in rois])
        self.polys = [np.asarray(r["polygon"], dtype=np.float32).reshape(-1, 1, 2) for r in rois]

    def __len__(self):
        return len(self.lane_ids)

    def assign(self, pts_px: np.ndarray) -> np.ndarray:
        """[K, 2] pixel points -> lane index per point, -1 if outside every ROI (first ROI wins)."""
        out = np.full(len(pts_px), -1, dtype=np.int64)
        for k, (x, y) in enumerate(np.asarray(pts_px, dtype=np.float32)):
            for i, poly in enumerate(self.polys):
                if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                    out[k] = i
                    break
        return out


def lane_polygons(H: np.ndarray, n_lanes: int, length_m: float, lane_width=LANE_WIDTH_M,
                  x0=0.0, y0=0.0) -> list[list[list[float]]]:  # fmt: skip
    """Split the road rectangle [x0, x0 + n*w] x [y0, y0 + L] (metres) into lane polygons in pixels."""
    Hinv = np.linalg.inv(np.asarray(H, dtype=np.float64))
    polys = []
    for i in range(n_lanes):
        xa, xb = x0 + i * lane_width, x0 + (i + 1) * lane_width
        world = np.array([[xa, y0], [xb, y0], [xb, y0 + length_m], [xa, y0 + length_m]], np.float64)
        px = cv2.perspectiveTransform(world.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        polys.append([[round(float(x), 1), round(float(y), 1)] for x, y in px])
    return polys
