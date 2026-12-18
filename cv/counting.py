"""Tracks -> traffic measurements in time windows (contract v1, cv_obs.parquet).

Pure numpy/pandas, no detector: ``infer.py`` feeds it one frame of tracks at a time, and the tests
feed it synthetic tracks.

The definitions match the Baku-Sim E2 lane-area detectors (``baku_sim/network.py``, ``convert.py``),
so CV values can overwrite the same dataset channels without conversion:

* ``count_<class>`` vehicles that **entered** the lane ROI in the window (flow = count / window).
  The ``lane_id="all"`` row counts each track once, even if it changed lanes.
* ``speed_kmh``  vehicle-time weighted mean speed of the vehicles inside the ROI
  (every vehicle-frame is one sample). An empty road reports ``free_flow_kmh``, as Baku-Sim does
  with the speed limit; it is never NaN.
* ``density_veh_km`` mean number of vehicles inside the ROI / ROI length (per lane; "all" = mean over lanes).
* ``occupancy``  **percent** (0-100) of the ROI length covered by vehicles, averaged over frames
  (E2 occupancy; "all" = mean over lanes). Vehicle lengths are class priors.
* ``n_tracks``   distinct tracks seen inside the ROI during the window.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

from .geometry import LaneROIs, ground_points, to_metres

CLASSES = ("car", "bus", "van", "others")
VEHICLE_LENGTH_M = {"car": 4.5, "van": 5.5, "bus": 12.0, "others": 8.0}
DEFAULT_FREE_FLOW_KMH = 50.0  # Baku-Sim default lane speed limit (13.89 m/s)

OBS_COLUMNS = [
    "window_start", "window_end", "camera_id", "edge_id", "lane_id",
    *[f"count_{c}" for c in CLASSES], "count_total",
    "density_veh_km", "speed_kmh", "n_tracks", "occupancy",
]  # fmt: skip


class _Acc:
    """Accumulator of one lane (or of 'all') during one window."""

    def __init__(self):
        self.entries = Counter()
        self.tracks = set()
        self.in_roi = 0  # vehicle-frames inside the ROI
        self.occ = 0.0  # sum over frames of occupancy %
        self.spd_sum = 0.0
        self.spd_n = 0


class TrafficCounter:
    def __init__(self, cam_cfg: dict, fps: float, start_time=None, window_s: float | None = None):
        self.cfg = cam_cfg
        self.fps = float(fps)
        self.window_s = float(window_s or cam_cfg.get("window_s", 60.0))
        self.t0 = pd.Timestamp(start_time or cam_cfg.get("start_time") or "2026-03-02 07:00:00")
        self.rois = LaneROIs(cam_cfg.get("rois", []))
        if len(self.rois) == 0:
            raise ValueError("camera config has no rois")
        H = cam_cfg.get("homography")
        self.H = np.asarray(H, dtype=np.float64) if H is not None else None
        self.free_flow = float(cam_cfg.get("free_flow_kmh", DEFAULT_FREE_FLOW_KMH))
        self.veh_len = {**VEHICLE_LENGTH_M, **(cam_cfg.get("vehicle_length_m") or {})}
        self.min_frames = int(cam_cfg.get("min_frames_in_roi", 3))
        self.speed_window_s = float(cam_cfg.get("speed_window_s", 1.0))
        self.max_speed = float(cam_cfg.get("max_speed_kmh", 200.0))

        self._votes: dict[int, Counter] = defaultdict(Counter)
        self._hist: dict[int, deque] = {}
        self._spd: dict[int, deque] = {}
        self._streak: dict[int, tuple[int, int]] = {}
        self._counted_lane: set[tuple[int, int]] = set()
        self._counted_all: set[int] = set()
        self.total_counts = Counter()  # cumulative entries per lane index (for the live HUD)
        self.total_all = 0
        self._win = 0
        self._frames_in_win = 0
        self._reset()
        self.rows: list[dict] = []
        self.track_log: list[tuple] = []
        self._last_t = 0.0

    # ---------------------------------------------------------------- internals
    def _reset(self):
        self._acc = [_Acc() for _ in range(len(self.rois))]
        self._all = _Acc()
        self._frames_in_win = 0

    def cls_of(self, tid: int) -> str:
        v = self._votes.get(tid)
        return v.most_common(1)[0][0] if v else "others"

    def _speed(self, tid: int, t: float, xy) -> float | None:
        h = self._hist.setdefault(tid, deque())
        h.append((t, float(xy[0]), float(xy[1])))
        while h and t - h[0][0] > self.speed_window_s:
            h.popleft()
        t_old, x_old, y_old = h[0]
        dt = t - t_old
        if dt < 0.3 * self.speed_window_s:
            return None
        v = float(np.hypot(xy[0] - x_old, xy[1] - y_old) / dt * 3.6)
        if v > self.max_speed:
            return None
        s = self._spd.setdefault(tid, deque(maxlen=5))
        s.append(v)
        return float(np.median(s))

    def _flush(self, end_t: float):
        ws = self.t0 + pd.Timedelta(seconds=self._win * self.window_s)
        we = self.t0 + pd.Timedelta(seconds=min((self._win + 1) * self.window_s, end_t))
        nf = max(self._frames_in_win, 1)
        base = {"window_start": ws, "window_end": we, "camera_id": str(self.cfg["camera_id"]),
                "edge_id": str(self.cfg["edge_id"])}  # fmt: skip
        dens, occs = [], []
        for i, a in enumerate(self._acc):
            d = a.in_roi / nf / (self.rois.length_m[i] / 1000.0)
            o = a.occ / nf
            dens.append(d)
            occs.append(o)
            self.rows.append(self._row(base, self.rois.lane_ids[i], a, d, o))
        self.rows.append(
            self._row(base, "all", self._all, float(np.mean(dens)), float(np.mean(occs)))
        )

    def _row(self, base, lane_id, a: _Acc, dens, occ):
        counts = {f"count_{c}": int(a.entries.get(c, 0)) for c in CLASSES}
        return {
            **base,
            "lane_id": lane_id,
            **counts,
            "count_total": int(sum(counts.values())),
            "density_veh_km": float(dens),
            "speed_kmh": float(a.spd_sum / a.spd_n) if a.spd_n else self.free_flow,
            "n_tracks": len(a.tracks),
            "occupancy": float(min(occ, 100.0)),
        }

    # ---------------------------------------------------------------- public
    def update(self, frame_idx: int, xyxy, track_ids, classes, conf=None) -> list[dict]:
        """Add one frame of tracks. ``classes`` are class names. Returns per-box info for drawing."""
        t = frame_idx / self.fps
        win = int(t // self.window_s)
        while win > self._win:  # close finished windows (empty ones too, if frames were skipped)
            self._flush(end_t=(self._win + 1) * self.window_s)
            self._win += 1
            self._reset()
        self._frames_in_win += 1
        self._last_t = t + 1.0 / self.fps

        xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        ids = [int(i) for i in track_ids]
        pts = ground_points(xyxy)
        lanes = self.rois.assign(pts)
        world = to_metres(pts, self.H) if self.H is not None else None
        occ_m = np.zeros(len(self.rois))
        n_in = np.zeros(len(self.rois), dtype=np.int64)
        info = []
        for k, tid in enumerate(ids):
            self._votes[tid][classes[k]] += 1
            spd = self._speed(tid, t, world[k]) if world is not None else None
            lane = int(lanes[k])
            cls = self.cls_of(tid)
            if lane >= 0:
                a = self._acc[lane]
                n_in[lane] += 1
                occ_m[lane] += self.veh_len.get(cls, 5.0)
                a.tracks.add(tid)
                self._all.tracks.add(tid)
                if spd is not None:
                    a.spd_sum += spd
                    a.spd_n += 1
                    self._all.spd_sum += spd
                    self._all.spd_n += 1
                prev_lane, streak = self._streak.get(tid, (-1, 0))
                streak = streak + 1 if prev_lane == lane else 1
                self._streak[tid] = (lane, streak)
                if streak >= self.min_frames and (tid, lane) not in self._counted_lane:
                    self._counted_lane.add((tid, lane))
                    a.entries[cls] += 1
                    self.total_counts[lane] += 1
                    if tid not in self._counted_all:
                        self._counted_all.add(tid)
                        self._all.entries[cls] += 1
                        self.total_all += 1
            else:
                self._streak[tid] = (-1, 0)
            lane_id = self.rois.lane_ids[lane] if lane >= 0 else None
            c = float(conf[k]) if conf is not None else np.nan
            wx, wy = (
                (float(world[k][0]), float(world[k][1])) if world is not None else (np.nan, np.nan)
            )
            self.track_log.append((frame_idx, t, tid, cls, c, *map(float, xyxy[k]), lane_id, wx, wy,
                                   np.nan if spd is None else spd))  # fmt: skip
            info.append({"track_id": tid, "cls": cls, "lane": lane_id, "speed_kmh": spd})
        for i, a in enumerate(self._acc):
            a.in_roi += int(n_in[i])
            a.occ += min(100.0, 100.0 * occ_m[i] / self.rois.length_m[i])
        return info

    def live(self) -> dict:
        """Current-window state for the on-video HUD."""
        a = self._all
        return {
            "window": self._win,
            "count_window": int(sum(a.entries.values())),
            "count_total": self.total_all,
            "lane_totals": {
                self.rois.lane_ids[i]: self.total_counts[i] for i in range(len(self.rois))
            },
            "speed_kmh": a.spd_sum / a.spd_n if a.spd_n else None,
        }

    def finalize(self) -> pd.DataFrame:
        """Close the last (possibly partial) window and return the cv_obs table."""
        if self._frames_in_win > 0:
            self._flush(end_t=self._last_t)
            self._reset()
            self._frames_in_win = 0
        df = pd.DataFrame(self.rows, columns=OBS_COLUMNS)
        for c in [f"count_{c}" for c in CLASSES] + ["count_total", "n_tracks"]:
            df[c] = df[c].astype("int32")
        for c in ("density_veh_km", "speed_kmh", "occupancy"):
            df[c] = df[c].astype("float32")
        return df

    def tracks_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.track_log,
            columns=["frame", "t_s", "track_id", "cls", "conf", "x1", "y1", "x2", "y2",
                     "lane_id", "x_m", "y_m", "speed_kmh"],
        )  # fmt: skip
