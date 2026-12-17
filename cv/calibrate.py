"""Make a camera_config.yaml (contract v1, section 4) from 4 points on the road.

1. Snapshot with a pixel grid, to read coordinates:
       python -m cv.calibrate snapshot --video data/videos/cam01.mp4 --out cam01_grid.png
2. Pick the 4 corners of the watched lanes, in this order: near-left, near-right, far-right, far-left
   (a rectangle on the road: n_lanes x 3.5 m wide, length_m long, e.g. between two lane markings).
       python -m cv.calibrate make --video data/videos/cam01.mp4 --camera-id cam01 --edge-id <SUMO edge> \
           --pixels "212,530;610,530;520,250;395,250" --length-m 60 \
           --net sim/baku.net.xml --facing toward \
           --start-time "2026-03-02 07:00" --out configs/cameras/cam01.yaml
   This computes the pixel->metre homography and splits the rectangle into one ROI per lane.
   With --net the lane count, the SUMO lane ids (in image order) and free_flow_kmh (the lane speed
   limit, which Baku-Sim reports on an empty road) come from the network; --facing says whether the
   camera sees headlights (toward) or rear lights (away). Without --net give --lanes; lane ids are then
   <edge>_0 .. <edge>_{n-1} from image-left (or --lane-ids). SUMO's _0 is the rightmost driving lane.
3. Check it: ROIs plus a 10 m grid projected back onto the frame must lie on the road.
       python -m cv.calibrate check --video data/videos/cam01.mp4 --camera-config configs/cameras/cam01.yaml --out check.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from .counting import CLASSES, DEFAULT_FREE_FLOW_KMH
from .geometry import LANE_WIDTH_M, homography_from_points, lane_polygons


def read_frame(video: str, idx: int = 0) -> np.ndarray:
    p = Path(video)
    if p.is_dir():
        files = sorted(p.glob("img*.jpg")) or sorted(p.glob("*.jpg"))
        return cv2.imread(str(files[idx]))
    cap = cv2.VideoCapture(str(p))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise FileNotFoundError(video)
    return frame


def parse_points(s: str) -> list[list[float]]:
    return [[float(v) for v in p.split(",")] for p in s.strip().split(";")]


SUMO_DET_LEN_M = 150.0  # baku_sim.network.detectors_xml: E2 covers the last 150 m of each lane


def sumo_edge_info(net_file: str, edge_id: str) -> dict:
    """Read one edge of a SUMO .net.xml (no sumolib needed).

    Returns lane ids in SUMO index order (_0 = rightmost in the driving direction), the free-flow
    speed Baku-Sim reports on an empty lane (the lane speed limit), the E2 detector length and
    whether the edge is a Baku-Sim sensor (an incoming edge of a traffic light).
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(net_file).getroot()
    edge = next(
        (
            e
            for e in root.iter("edge")
            if e.get("id") == edge_id and e.get("function") != "internal"
        ),
        None,
    )
    if edge is None:
        raise KeyError(f"edge {edge_id!r} not in {net_file}")
    lanes = [
        ln
        for ln in sorted(edge.iter("lane"), key=lambda ln: int(ln.get("index")))
        if "passenger" not in (ln.get("disallow") or "").split()
        and (ln.get("allow") is None or "passenger" in ln.get("allow").split())
    ]
    length = float(lanes[0].get("length"))
    sensors = {c.get("from") for c in root.iter("connection") if c.get("tl")}
    return {
        "lane_ids": [ln.get("id") for ln in lanes],
        "free_flow_kmh": round(max(float(ln.get("speed")) for ln in lanes) * 3.6, 1),
        "length_m": length,
        "det_length_m": min(SUMO_DET_LEN_M, max(length - 1.0, 5.0)),
        "name": edge.get("name"),
        "is_sensor": edge_id in sensors,
    }


def lane_ids_left_to_right(sumo_lane_ids: list[str], facing: str) -> list[str]:
    """Order SUMO lanes as they appear in the image, left to right.

    facing="away": camera looks in the driving direction (sees rear lights) -> the rightmost lane
    (_0) is on the image right. facing="toward": traffic drives toward the camera -> _0 is on the
    image left.
    """
    if facing == "away":
        return list(reversed(sumo_lane_ids))
    if facing == "toward":
        return list(sumo_lane_ids)
    raise ValueError("facing must be 'away' or 'toward'")


def make_config(camera_id, edge_id, pixels, n_lanes, length_m, image_size, fps=25.0, lane_width=LANE_WIDTH_M,
                lane_ids=None, sensor_id=None, start_time=None, video=None, free_flow_kmh=None,
                sumo=None) -> dict:  # fmt: skip
    width = n_lanes * lane_width
    world = [[0.0, 0.0], [width, 0.0], [width, length_m], [0.0, length_m]]
    H = homography_from_points(pixels, world)
    polys = lane_polygons(H, n_lanes, length_m, lane_width)
    lane_ids = lane_ids or [f"{edge_id}_{i}" for i in range(n_lanes)]
    cfg = {
        "camera_id": camera_id,
        "video": video or f"{camera_id}.mp4",
        "fps": float(fps),
        "image_size": list(image_size),
        "edge_id": edge_id,
        "sensor_id": sensor_id or edge_id,
        "rois": [{"lane_id": lid, "polygon": poly, "length_m": float(length_m)} for lid, poly in zip(lane_ids, polys, strict=True)],  # fmt: skip
        "homography": [[float(v) for v in row] for row in H],
        "class_names": list(CLASSES),
        "calibration": {"pixels": pixels, "world_m": world, "lane_width_m": lane_width},
        "free_flow_kmh": float(free_flow_kmh or DEFAULT_FREE_FLOW_KMH),
        "tracker": "bytetrack",
    }
    if sumo:
        cfg["sumo"] = sumo
    if start_time:
        cfg["start_time"] = str(start_time)
    return cfg


def draw_check(frame: np.ndarray, cfg: dict, step_m=10.0) -> np.ndarray:
    img = frame.copy()
    Hinv = np.linalg.inv(np.asarray(cfg["homography"], float))
    cal = cfg.get("calibration", {})
    world = np.asarray(cal.get("world_m", [[0, 0], [7, 0], [7, 60], [0, 60]]), float)
    x0, x1, y0, y1 = world[:, 0].min(), world[:, 0].max(), world[:, 1].min(), world[:, 1].max()

    def px(pts):
        return (
            cv2.perspectiveTransform(np.asarray(pts, float).reshape(-1, 1, 2), Hinv)
            .reshape(-1, 2)
            .astype(int)
        )

    for y in np.arange(y0, y1 + 1e-6, step_m):
        a, b = px([[x0, y], [x1, y]])
        cv2.line(img, tuple(a), tuple(b), (255, 255, 0), 1)
        cv2.putText(
            img, f"{y:.0f} m", tuple(b + [6, 4]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1
        )
    for r in cfg["rois"]:
        p = np.asarray(r["polygon"], np.int32)
        cv2.polylines(img, [p], True, (0, 200, 255), 2)
        cv2.putText(
            img,
            r["lane_id"],
            tuple(p[0] + [4, -6]),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 255),
            2,
        )
    for x, y in np.asarray(cal.get("pixels", []), int):
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
    return img


def grid(frame: np.ndarray, step=50) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    for x in range(0, w, step):
        cv2.line(
            img, (x, 0), (x, h), (255, 255, 255) if x % (step * 4) == 0 else (120, 120, 120), 1
        )
        if x % (step * 2) == 0:
            cv2.putText(img, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    for y in range(0, h, step):
        cv2.line(
            img, (0, y), (w, y), (255, 255, 255) if y % (step * 4) == 0 else (120, 120, 120), 1
        )
        if y % (step * 2) == 0:
            cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    return img


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--video", required=True)
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--out", default="snapshot.png")
    m = sub.add_parser("make")
    m.add_argument("--video", required=True)
    m.add_argument("--camera-id", required=True)
    m.add_argument("--edge-id", required=True)
    m.add_argument("--sensor-id", default=None)
    m.add_argument(
        "--pixels",
        required=True,
        help='"x,y;x,y;x,y;x,y" near-left, near-right, far-right, far-left',
    )
    m.add_argument("--lanes", type=int, default=None, help="default: from --net")
    m.add_argument("--length-m", type=float, required=True)
    m.add_argument("--lane-width", type=float, default=LANE_WIDTH_M)
    m.add_argument("--lane-ids", default=None, help="comma separated, image-left to image-right")
    m.add_argument("--net", default=None, help="SUMO .net.xml: lane ids, count and speed limit")
    m.add_argument(
        "--facing",
        choices=["away", "toward"],
        default=None,
        help="with --net: camera sees rear lights (away) or headlights (toward)",
    )
    m.add_argument("--free-flow-kmh", type=float, default=None, help="default: from --net, else 50")
    m.add_argument("--start-time", default=None, help="wall-clock time of the first frame")
    m.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--video", required=True)
    c.add_argument("--camera-config", required=True)
    c.add_argument("--frame", type=int, default=0)
    c.add_argument("--out", default="calibration_check.png")
    a = ap.parse_args()

    if a.cmd == "snapshot":
        cv2.imwrite(a.out, grid(read_frame(a.video, a.frame)))
        print(f"-> {a.out}")
    elif a.cmd == "make":
        frame = read_frame(a.video)
        cap = cv2.VideoCapture(a.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()
        lane_ids = a.lane_ids.split(",") if a.lane_ids else None
        n_lanes, free_flow, sumo = a.lanes, a.free_flow_kmh, None
        if a.net:
            info = sumo_edge_info(a.net, a.edge_id)
            if not info["is_sensor"]:
                print(
                    f"WARNING: {a.edge_id} is not a Baku-Sim sensor edge (no traffic light at its end)"
                )
            if lane_ids is None:
                if a.facing is None and len(info["lane_ids"]) > 1:
                    ap.error("--net with a multi-lane edge needs --facing away|toward")
                lane_ids = lane_ids_left_to_right(info["lane_ids"], a.facing or "toward")
            n_lanes = n_lanes or len(lane_ids)
            free_flow = free_flow or info["free_flow_kmh"]
            sumo = {k: info[k] for k in ("name", "length_m", "det_length_m", "is_sensor")}
            if a.length_m > info["det_length_m"] + 1:
                print(
                    f"note: ROI ({a.length_m} m) is longer than the SUMO detector ({info['det_length_m']:.0f} m)"
                )
        if n_lanes is None:
            ap.error("--lanes is required without --net")
        if lane_ids is not None and len(lane_ids) != n_lanes:
            ap.error(f"{len(lane_ids)} lane ids for {n_lanes} lanes")
        cfg = make_config(a.camera_id, a.edge_id, parse_points(a.pixels), n_lanes, a.length_m,
                          (frame.shape[1], frame.shape[0]), fps, a.lane_width, lane_ids, a.sensor_id,
                          a.start_time, Path(a.video).name, free_flow, sumo)  # fmt: skip
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        png = Path(a.out).with_suffix(".png")
        cv2.imwrite(str(png), draw_check(frame, cfg))
        print(f"-> {a.out} (check image {png})")
    else:
        cfg = yaml.safe_load(Path(a.camera_config).read_text(encoding="utf-8"))
        cv2.imwrite(a.out, draw_check(read_frame(a.video, a.frame), cfg))
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
