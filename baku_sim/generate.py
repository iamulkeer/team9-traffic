"""Simulate N days of traffic on the Baku SUMO network and record E2 detector output.

    # with the Part 5 network (OSM Baku fragment)
    python -m baku_sim.generate --net sim/baku.net.xml --days 60 --out data/baku_sim_raw
    # fallback / smoke test: 4x4 grid
    python -m baku_sim.generate --grid --days 2 --out data/baku_sim_raw --jobs 2
    # quick calibration of demand on one day:  --days 1 --peak-vph 6000

Each day is an independent SUMO run 00:00-24:00 (empty network at midnight), so days run in
parallel (--jobs). Demand follows a daily profile (morning + evening peaks, lighter weekends,
+/-10% day-to-day variation). 5-10 incidents close one lane for 30-90 min (rerouter).
Traffic lights run their fixed-time programs from the net file.

Output: <out>/net.net.xml, <out>/manifest.json, <out>/incidents.json,
        <out>/day_XX/{trips.rou.xml, det.add.xml, incidents.add.xml, e2.parquet, sumo.log}
Then:   python -m baku_sim.convert --raw data/baku_sim_raw
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .network import detectors_xml, make_grid_net, od_edges, read_net, sensor_edges, sumo_bin

# share of peak demand per hour (index = hour of day)
WEEKDAY = [0.08, 0.05, 0.04, 0.04, 0.06, 0.15, 0.40, 0.85, 1.00, 0.80, 0.60, 0.58,
           0.62, 0.60, 0.60, 0.68, 0.85, 1.00, 0.95, 0.75, 0.55, 0.40, 0.25, 0.14]  # fmt: skip
WEEKEND = [0.12, 0.08, 0.05, 0.04, 0.04, 0.06, 0.12, 0.22, 0.35, 0.48, 0.58, 0.64,
           0.66, 0.65, 0.62, 0.60, 0.62, 0.65, 0.62, 0.55, 0.48, 0.40, 0.30, 0.20]  # fmt: skip


def hourly_profile(day: pd.Timestamp) -> np.ndarray:
    return np.array(WEEKEND if day.day_of_week >= 5 else WEEKDAY)


def trips_xml(day: pd.Timestamp, src, dst, peak_vph: float, rng) -> str:
    prof = hourly_profile(day) * rng.uniform(0.9, 1.1)
    lines = ['<routes>', '    <vType id="car" vClass="passenger" sigma="0.5"/>',
             '    <vType id="bus" vClass="bus" length="12" maxSpeed="20"/>']  # fmt: skip
    deps = []
    for h in range(24):  # Poisson arrivals within each hour
        n = rng.poisson(peak_vph * prof[h])
        deps.extend(np.sort(rng.uniform(h * 3600, (h + 1) * 3600, n)))
    for i, t in enumerate(deps):
        o, d = rng.choice(src), rng.choice(dst)
        if o == d:
            continue
        vt = "bus" if rng.random() < 0.04 else "car"
        lines.append(
            f'    <trip id="v{i}" type="{vt}" depart="{t:.1f}" from="{o}" to="{d}" '
            f'departLane="best" departSpeed="max"/>'
        )
    lines.append("</routes>")
    return "\n".join(lines) + "\n"


def plan_incidents(net, sensors, days, n_min=5, n_max=10, rng=None) -> list[dict]:
    rng = rng or np.random.default_rng(0)
    out = []
    for k in range(int(rng.integers(n_min, n_max + 1))):
        e = net.getEdge(str(rng.choice(sensors)))
        lanes = [ln for ln in e.getLanes() if ln.allows("passenger")]
        if len(lanes) < 2:  # keep at least one lane open
            continue
        lane = lanes[int(rng.integers(len(lanes)))].getID()
        begin = int(rng.choice([7, 8, 9, 12, 16, 17, 18]) * 3600 + rng.integers(0, 3000))
        out.append(
            {
                "id": f"inc{k}",
                "day": int(rng.integers(days)),
                "edge": e.getID(),
                "lane": lane,
                "begin_s": begin,
                "end_s": begin + int(rng.integers(30, 91)) * 60,
            }
        )
    return out


def incidents_xml(incidents: list[dict], net) -> str:
    lines = ["<additional>"]
    for inc in incidents:
        upstream = [e.getID() for e in net.getEdge(inc["edge"]).getIncoming()] or [inc["edge"]]
        lines += [
            f'    <rerouter id="rr_{inc["id"]}" edges="{" ".join(upstream + [inc["edge"]])}">',
            f'        <interval begin="{inc["begin_s"]}" end="{inc["end_s"]}">',
            f'            <closingLaneReroute id="{inc["lane"]}" disallow="all"/>',
            "        </interval>",
            "    </rerouter>",
        ]
    lines.append("</additional>")
    return "\n".join(lines) + "\n"


def run_day(day_dir: str, net_file: str, seed: int, keep_xml: bool = False) -> dict:
    d = Path(day_dir)
    cmd = [
        sumo_bin("sumo"), "-n", net_file, "-r", str(d / "trips.rou.xml"),
        "-a", f"{d / 'det.add.xml'},{d / 'incidents.add.xml'}",
        "--begin", "0", "--end", "86400", "--seed", str(seed),
        "--no-step-log", "true", "--no-warnings", "true", "--duration-log.statistics", "true",
        "--time-to-teleport", "300", "--ignore-route-errors", "true",
        "--device.rerouting.probability", "0.3", "--device.rerouting.period", "300",
    ]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True)
    (d / "sumo.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"SUMO failed on {d}: {r.stderr[-500:]}")
    # keep a small parquet instead of the big XML (60 days of XML would be several GB)
    from .convert import parse_e2

    parse_e2(d / "e2.out.xml").to_parquet(d / "e2.parquet", index=False)
    if not keep_xml:
        (d / "e2.out.xml").unlink()
    return {"day_dir": str(d), "ok": True}


def generate(out, net=None, grid=False, days=60, start="2026-03-02", peak_vph=8000, jobs=4, seed=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    net_file = out / "net.net.xml"
    if grid:
        make_grid_net(net_file)
    else:
        shutil.copy(net, net_file)
    netobj = read_net(net_file)
    sensors = sensor_edges(netobj)
    src, dst = od_edges(netobj)
    rng = np.random.default_rng(seed)
    incidents = plan_incidents(netobj, sensors, days, rng=rng)
    (out / "incidents.json").write_text(json.dumps(incidents, indent=2))

    day0 = pd.Timestamp(start)
    tasks = []
    for k in range(days):
        day = day0 + pd.Timedelta(days=k)
        dd = out / f"day_{k:02d}"
        dd.mkdir(exist_ok=True)
        (dd / "trips.rou.xml").write_text(trips_xml(day, src, dst, peak_vph, rng))
        (dd / "det.add.xml").write_text(detectors_xml(netobj, sensors, "e2.out.xml", freq=300))
        (dd / "incidents.add.xml").write_text(
            incidents_xml([i for i in incidents if i["day"] == k], netobj)
        )
        tasks.append((str(dd), str(net_file), seed + k))

    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(run_day, *zip(*tasks, strict=True)):
            print("done", r["day_dir"], flush=True)

    manifest = {
        "start": str(day0),
        "days": days,
        "net": str(net_file),
        "sensors": sensors,
        "peak_vph": peak_vph,
        "grid_fallback": bool(grid),
        "n_incidents": len(incidents),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", help="SUMO .net.xml from Part 5")
    ap.add_argument("--grid", action="store_true", help="use a 4x4 grid instead")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--start", default="2026-03-02", help="first day (a Monday)")
    ap.add_argument(
        "--peak-vph",
        type=float,
        default=None,
        help="vehicles/hour entering the network at peak (grid default 8000). Calibrate for the "
        "Baku net: at peak, mean detector speed should drop to ~50%% of the night value.",
    )
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/baku_sim_raw")
    a = ap.parse_args()
    if not a.grid and not a.net:
        ap.error("--net or --grid required")
    vph = a.peak_vph or (8000 if a.grid else 4000)
    generate(a.out, a.net, a.grid, a.days, a.start, vph, a.jobs, a.seed)


if __name__ == "__main__":
    main()
