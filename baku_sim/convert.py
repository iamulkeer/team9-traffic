"""SUMO E2 detector output (all days) -> team9 dataset format (same as METR-LA).

    python -m baku_sim.convert --raw data/baku_sim_raw            # -> data/processed/baku-sim

Per sensor (= incoming edge of a signalised junction, lanes aggregated), 5-min resolution:
    speed      km/h, vehicle-time weighted over lanes; empty road -> free-flow (lane speed limit)
    flow       veh/h  (vehicles entering the detectors)
    occupancy  %      (mean over lanes)
Extra graph arrays: edge_id, lanes; extra meta: incidents.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from data_etl.dataset import data_root
from data_etl.graph import gaussian_adjacency, graph_report
from data_etl.writer import write_dataset

from .network import BAKU_CENTER, edge_graph, read_net

MIN_OCCUPANCY = 5.0  # % ; congestion = slow AND dense (see contracts)


def parse_e2(path: Path) -> pd.DataFrame:
    rows = []
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "interval":
            a = el.attrib
            rows.append(
                (
                    float(a["begin"]),
                    a["id"],
                    float(a.get("sampledSeconds", 0)),
                    float(a.get("nVehEntered", 0)),
                    float(a.get("meanSpeed", -1)),
                    float(a.get("meanOccupancy", 0)),
                    float(a.get("maxJamLengthInMeters", 0)),
                )
            )
            el.clear()
    return pd.DataFrame(
        rows, columns=["begin", "det", "sampled_s", "entered", "speed_ms", "occ", "jam_m"]
    )


def offset_right(shape, d):
    """Shift a polyline d metres to the right of its direction (so both directions are visible)."""
    p = np.asarray(shape, float)
    if len(p) < 2:
        return p
    seg = np.diff(p, axis=0)
    n = np.c_[seg[:, 1], -seg[:, 0]] / np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
    nv = np.vstack([n[:1], (n[:-1] + n[1:]) / 2, n[-1:]]) if len(n) > 1 else np.vstack([n, n])
    return p + d * nv


def lane_of(det_id: str) -> str:
    return det_id[len("e2_") :]


def edge_of(lane_id: str) -> str:
    return lane_id.rsplit("_", 1)[0]


def convert(raw: Path, out: Path | None = None, freq="5min", name="baku-sim") -> Path:
    raw = Path(raw)
    man = json.loads((raw / "manifest.json").read_text())
    net = read_net(raw / "net.net.xml")
    sensors = man["sensors"]
    day0 = pd.Timestamp(man["start"])
    vmax = {e: max(ln.getSpeed() for ln in net.getEdge(e).getLanes()) * 3.6 for e in sensors}

    frames = []
    for k in range(man["days"]):
        dd = raw / f"day_{k:02d}"
        df = (
            pd.read_parquet(dd / "e2.parquet")
            if (dd / "e2.parquet").exists()
            else parse_e2(dd / "e2.out.xml")
        )
        df["time"] = day0 + pd.Timedelta(days=k) + pd.to_timedelta(df["begin"], unit="s")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["edge"] = df["det"].map(lambda d: edge_of(lane_of(d)))
    df["bin"] = df["time"].dt.floor(freq)
    df["spd_x_t"] = np.where(df["speed_ms"] >= 0, df["speed_ms"] * 3.6 * df["sampled_s"], 0.0)

    g = df.groupby(["bin", "edge"]).agg(
        spd_x_t=("spd_x_t", "sum"),
        sampled=("sampled_s", "sum"),
        entered=("entered", "sum"),
        occ=("occ", "mean"),
    )
    g["speed"] = np.where(g["sampled"] > 0, g["spd_x_t"] / g["sampled"].clip(lower=1e-6), np.nan)
    bin_h = pd.Timedelta(freq).total_seconds() / 3600
    g["flow"] = g["entered"] / bin_h

    index = pd.date_range(day0, periods=man["days"] * 288, freq=freq)
    feats = {}
    observed = None
    for col in ("speed", "flow", "occ"):
        w = g[col].unstack("edge").reindex(index=index, columns=sensors)
        if col == "speed":  # no vehicles on the detector -> speed limit, not "missing"
            observed = w.notna().to_numpy()
            w = w.fillna(pd.Series(vmax)).clip(lower=0.5)
        else:
            w = w.fillna(0.0)
        feats["occupancy" if col == "occ" else col] = w

    dist, lat, lon = edge_graph(net, sensors)
    adj = gaussian_adjacency(dist, 0.1)
    incidents = json.loads((raw / "incidents.json").read_text())
    out = out or data_root() / name
    path = write_dataset(
        out,
        name=name,
        features=feats,
        dist=dist,
        lat=lat,
        lon=lon,
        speed_unit="km/h",
        adj=adj,
        freeflow_mask=observed,
        congestion_min_occupancy=MIN_OCCUPANCY,
        extra_graph={
            "edge_id": np.array(sensors),
            "lanes": np.array([net.getEdge(e).getLaneNumber() for e in sensors]),
        },
        extra_meta={
            "source": "SUMO E2 detectors",
            "grid_fallback": man.get("grid_fallback", False),
            "incidents": [
                {**i, "start_time": str(day0 + pd.Timedelta(days=i["day"], seconds=i["begin_s"]))}
                for i in incidents
            ],
        },
    )
    geometry = {}
    for e in sensors:  # road polylines for the dashboard map, shifted 4 m to the right
        pts = []
        for x, y in offset_right(net.getEdge(e).getShape(), 4.0):
            if net.hasGeoProj():
                lo, la = net.convertXY2LonLat(x, y)
            else:
                la = BAKU_CENTER[0] + y / 111_320.0
                lo = BAKU_CENTER[1] + x / (111_320.0 * np.cos(np.radians(BAKU_CENTER[0])))
            pts.append([round(lo, 6), round(la, 6)])
        geometry[e] = pts
    (path / "geometry.json").write_text(json.dumps(geometry))
    print(f"[{name}] T={len(index)} N={len(sensors)} -> {path}")
    print("graph:", graph_report(adj))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/baku_sim_raw")
    ap.add_argument("--out", default=None)
    ap.add_argument("--name", default="baku-sim")
    a = ap.parse_args()
    convert(Path(a.raw), Path(a.out) if a.out else None, name=a.name)


if __name__ == "__main__":
    main()
