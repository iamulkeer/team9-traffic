"""SUMO network helpers: grid fallback, E2 "virtual camera" detectors, edge graph, coordinates."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

BAKU_CENTER = (40.3777, 49.8920)  # lat, lon (used only when the net has no geo projection)


def sumo_bin(name: str) -> str:
    path = shutil.which(name)
    if path:
        return path
    try:
        import sumo  # eclipse-sumo wheel

        cand = Path(sumo.SUMO_HOME) / "bin" / name
        if cand.exists():
            return str(cand)
    except ImportError:
        pass
    raise FileNotFoundError(f"{name} not found: pip install eclipse-sumo")


def make_grid_net(out: Path, n=4, length=200.0, lanes=2) -> Path:
    """Fallback network: n x n grid with traffic lights and 100 m feeder roads."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sumo_bin("netgenerate"),
            "--grid",
            f"--grid.number={n}",
            f"--grid.length={length}",
            "--grid.attach-length=100",
            f"--default.lanenumber={lanes}",
            "--default.speed=13.89",
            "--default-junction-type=traffic_light",
            "--tls.default-type=static",
            "--no-turnarounds=true",
            "-o",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


def read_net(net_file: Path):
    import sumolib

    return sumolib.net.readNet(str(net_file), withInternal=False, withPrograms=True)


def sensor_edges(net, min_len: float = 5.0) -> list[str]:
    """Incoming edges of traffic-light junctions = where the 'virtual cameras' are."""
    edges = []
    for tls in net.getTrafficLights():
        for conn in tls.getConnections():
            edge = conn[0].getEdge()
            e = edge.getID()
            if e not in edges and edge.getLength() >= min_len:
                edges.append(e)
    return sorted(edges)


def detectors_xml(net, edges: list[str], out_file: str, det_len=150.0, freq=60) -> str:
    """E2 laneAreaDetectors covering the last `det_len` m of every lane (whole approach, like a camera)."""
    lines = ["<additional>"]
    for e in edges:
        for lane in net.getEdge(e).getLanes():
            if not lane.allows("passenger"):
                continue
            L = lane.getLength()
            if L < 1.0:
                continue
            ln = min(det_len, max(L - 0.1, 0.1))
            pos = max(0.0, L - ln)
            lines.append(
                f'    <laneAreaDetector id="e2_{lane.getID()}" lane="{lane.getID()}" '
                f'pos="{pos:.2f}" length="{ln:.2f}" freq="{freq}" file="{out_file}"/>'
            )
    lines.append("</additional>")
    return "\n".join(lines) + "\n"


def edge_graph(net, sensors: list[str]):
    """Directed road distance (m) between sensor edges along the network + coordinates.

    d(A, B) = length of the path from the end of A to the end of B.
    Returns dist [N,N] (inf if unreachable), lat [N], lon [N].
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    all_edges = [e for e in net.getEdges() if not e.isSpecial()]
    idx = {e.getID(): i for i, e in enumerate(all_edges)}
    rows, cols, w = [], [], []
    for e in all_edges:
        for nxt in e.getOutgoing():
            if nxt.getID() in idx:
                rows.append(idx[e.getID()])
                cols.append(idx[nxt.getID()])
                w.append(nxt.getLength())
    g = csr_matrix((w, (rows, cols)), shape=(len(all_edges), len(all_edges)))
    s_idx = [idx[s] for s in sensors]
    d = shortest_path(g, directed=True, indices=s_idx)[:, s_idx].astype(np.float32)

    lat, lon = [], []
    for s in sensors:
        shape = net.getEdge(s).getShape()
        x, y = shape[len(shape) // 2] if len(shape) > 2 else np.mean(shape, axis=0)
        if net.hasGeoProj():
            lo, la = net.convertXY2LonLat(x, y)
        else:  # local metres -> degrees around Baku centre
            la = BAKU_CENTER[0] + y / 111_320.0
            lo = BAKU_CENTER[1] + x / (111_320.0 * np.cos(np.radians(BAKU_CENTER[0])))
        lat.append(la)
        lon.append(lo)
    return d, np.array(lat), np.array(lon)


def od_edges(net):
    """Origins: edges without incoming links (network entries); destinations: without outgoing."""
    edges = [e for e in net.getEdges() if not e.isSpecial() and e.allows("passenger")]
    src = [e.getID() for e in edges if not e.getIncoming()]
    dst = [e.getID() for e in edges if not e.getOutgoing()]
    if len(src) < 2 or len(dst) < 2:  # e.g. OSM cut without dead ends
        ids = [e.getID() for e in edges if e.getLength() > 30]
        return ids, ids
    return src, dst
