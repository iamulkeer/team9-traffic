"""Figures: what Graph WaveNet learned about the road network, and congestion risk maps.

    python -m gnn.viz --dataset metr-la --model gwnet              # learned graph + risk map
    python -m gnn.viz --dataset metr-la --model stgcn --risk-only

Writes outputs/gnn/<dataset>/figures/<model>/: adj_learned.npy, adj_heatmap.png,
learned_vs_distance.png, learned_graph_stats.json, learned_links_map.html, risk_map.html.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_etl.dataset import load

from .congestion import TOP_K, forward_fill
from .data import extras_dir, run_dir


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


class _Geo:
    """Plain numpy view of the dataset's graph and coordinates."""

    def __init__(self, ds):
        self.adj = np.asarray(ds.adj, np.float32)
        self.lat = np.asarray(ds.lat, np.float64)
        self.lon = np.asarray(ds.lon, np.float64)
        self.sensor_ids = np.asarray(ds.sensor_ids).astype(str)


def fig_dir(dataset: str, model: str) -> Path:
    p = extras_dir(dataset) / "figures" / model
    p.mkdir(parents=True, exist_ok=True)
    return p


def haversine_km(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def learned_adjacency(rdir: Path) -> np.ndarray:
    ck = torch.load(Path(rdir) / "best.pt", map_location="cpu", weights_only=False)["model"]
    e1, e2 = ck["nodevec1"], ck["nodevec2"]
    return torch.softmax(torch.relu(e1 @ e2), dim=1).numpy()


def learned_graph(dataset: str, model: str = "gwnet", top_edges: int = 300) -> dict:
    """Compare Graph WaveNet's learned adjacency with the road-distance graph."""
    data = _Geo(load(dataset))
    out = fig_dir(dataset, model)
    a = learned_adjacency(run_dir(dataset, model))
    np.save(out / "adj_learned.npy", a)
    phys = data.adj.copy()
    n = len(a)

    # order sensors along the main geographic axis so both heatmaps are comparable
    order = np.argsort(data.lon + data.lat)
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, m, t in (
        (axs[0], phys, "Road-distance graph (input)"),
        (axs[1], a, "Learned adjacency (Graph WaveNet)"),
    ):
        off = m.copy()
        np.fill_diagonal(off, np.nan)
        im = ax.imshow(
            off[np.ix_(order, order)],
            cmap="viridis",
            interpolation="nearest",
            vmax=np.nanpercentile(off, 99.5),
        )
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("sensor (sorted by location)")
        ax.set_ylabel("sensor")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "adj_heatmap.png", dpi=130)
    plt.close(fig)

    # strongest learned links (off-diagonal)
    off = a.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(-off.ravel())[:top_edges]
    src, dst = np.unravel_index(flat, off.shape)
    dist_km = haversine_km(data.lat, data.lon)
    phys_off = phys.copy()
    np.fill_diagonal(phys_off, 0)
    is_phys = (phys_off[src, dst] > 0) | (phys_off[dst, src] > 0)
    rng = np.random.default_rng(0)
    rand_pairs = rng.integers(0, n, size=(5000, 2))
    rand_pairs = rand_pairs[rand_pairs[:, 0] != rand_pairs[:, 1]]
    stats = {
        "top_edges": top_edges,
        "share_also_in_road_graph": float(is_phys.mean()),
        "road_graph_density": float((phys_off > 0).mean()),
        "median_km_learned_top_edges": float(np.median(dist_km[src, dst])),
        "median_km_random_pairs": float(np.median(dist_km[rand_pairs[:, 0], rand_pairs[:, 1]])),
        "share_learned_top_edges_over_5km": float((dist_km[src, dst] > 5).mean()),
        "hub_sensors_most_incoming_weight": [
            str(s) for s in data.sensor_ids[np.argsort(-off.sum(0))[:10]]
        ],
    }
    (out / "learned_graph_stats.json").write_text(json.dumps(stats, indent=2))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(
        dist_km[rand_pairs[:, 0], rand_pairs[:, 1]],
        bins=40,
        alpha=0.5,
        density=True,
        label="random sensor pairs",
    )
    ax.hist(
        dist_km[src, dst], bins=40, alpha=0.7, density=True, label=f"top {top_edges} learned links"
    )
    ax.set_xlabel("straight-line distance (km)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learned_vs_distance.png", dpi=130)
    plt.close(fig)

    import folium

    m = folium.Map(
        location=[data.lat.mean(), data.lon.mean()], zoom_start=11, tiles="cartodbpositron"
    )
    road = folium.FeatureGroup(name="road-distance graph", show=False)
    ps, pd_ = np.nonzero(phys_off)
    for i, j in zip(ps, pd_, strict=False):
        folium.PolyLine(
            [(data.lat[i], data.lon[i]), (data.lat[j], data.lon[j])],
            color="#999999",
            weight=1,
            opacity=0.5,
        ).add_to(road)
    road.add_to(m)
    learned = folium.FeatureGroup(name=f"top {top_edges} learned links", show=True)
    w = off[src, dst]
    for i, j, wi, ph in zip(src, dst, w / w.max(), is_phys, strict=False):
        folium.PolyLine(
            [(data.lat[i], data.lon[i]), (data.lat[j], data.lon[j])],
            color="#1f77b4" if ph else "#d62728",
            weight=float(1 + 4 * wi),
            opacity=0.8,
            tooltip=f"{data.sensor_ids[i]} → {data.sensor_ids[j]}  w={off[i, j]:.3f}"
            f"{'' if ph else '  (not in road graph)'}",
        ).add_to(learned)
    learned.add_to(m)
    for i in range(n):
        folium.CircleMarker(
            (data.lat[i], data.lon[i]),
            radius=2,
            color="black",
            fill=True,
            tooltip=str(data.sensor_ids[i]),
        ).add_to(m)
    folium.LayerControl().add_to(m)
    m.get_root().html.add_child(
        folium.Element(
            "<div style='position:fixed;bottom:20px;left:20px;z-index:999;background:white;padding:6px;"
            "font:12px sans-serif;border:1px solid #ccc'>Learned links: <b style='color:#1f77b4'>blue</b> = also "
            "road-graph neighbours, <b style='color:#d62728'>red</b> = discovered by the model</div>"
        )
    )
    m.save(str(out / "learned_links_map.html"))
    return stats


def risk_map(dataset: str, model: str, horizon_min: int = 30, issue_time: str | None = None) -> str:
    """Folium map of P(congested) for one issue time (default: busiest test weekday at 17:00)."""
    import branca.colormap as cm
    import folium

    ds = load(dataset)
    geo = _Geo(ds)
    rdir = run_dir(dataset, model)
    from .stack import load_test_prob

    variant, origins, probs, steps = load_test_prob(ds, rdir)
    pz = np.load(rdir / "pred_test.npz")
    assert np.array_equal(origins, pz["origins"])
    k = horizon_min // 5 - 1
    if k + 1 not in steps:
        raise ValueError(f"horizon {horizon_min} min not available for p_congested={variant}")
    prob = probs[:, steps.index(k + 1)]  # [S, N]
    pred = pz["pred"][:, k].astype(np.float32)
    thr = np.asarray(ds.congestion["threshold"], np.float32)
    speed = np.asarray(ds.X[..., 0])
    filled = forward_fill(speed)
    issue = ds.issue_times(origins)
    if issue_time is None:
        cand = np.nonzero((issue.hour == 17) & (issue.minute == 0) & (issue.day_of_week < 5))[0]
        s = int(cand[np.argmax(prob[cand].mean(1))])
    else:
        s = int(np.nonzero(issue == np.datetime64(issue_time))[0][0])
    t = origins[s]
    now, target, p = filled[t - 1], speed[t + k], prob[s]
    top = set(np.argsort(-p)[:TOP_K].tolist())

    cmap = cm.LinearColormap(["#2ca02c", "#ffdd57", "#d62728"], vmin=0, vmax=1,
                             caption=f"P(congested in {horizon_min} min)")  # fmt: skip
    m = folium.Map(
        location=[geo.lat.mean(), geo.lon.mean()], zoom_start=11, tiles="cartodbpositron"
    )
    for i in np.argsort(p):  # high risk drawn last (on top)
        tip = (
            f"sensor {geo.sensor_ids[i]}{'  — TOP ' + str(TOP_K) if i in top else ''}<br>"
            f"P(congested) {p[i]:.2f}<br>now {now[i]:.0f}, predicted {pred[s, i]:.0f}, "
            f"actual {target[i]:.0f}<br>congestion threshold {thr[i]:.0f}"
        )
        folium.CircleMarker(
            (float(geo.lat[i]), float(geo.lon[i])),
            radius=9 if i in top else 5,
            color="black" if i in top else cmap(float(p[i])),
            weight=2 if i in top else 1,
            fill=True,
            fill_color=cmap(float(p[i])),
            fill_opacity=0.9,
            tooltip=tip,
        ).add_to(m)
    cmap.add_to(m)
    hits = sum(0 < target[i] < thr[i] for i in top)
    title = (
        f"{model} {dataset}: risk at {str(issue[s])[:16]} for +{horizon_min} min. "
        f"Black rings = top {TOP_K} at risk. Hits in top {TOP_K}: {hits}/{TOP_K}"
    )
    m.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;top:10px;left:50px;z-index:999;background:white;padding:6px;"
        f"font:13px sans-serif;border:1px solid #ccc'>{title}</div>"))  # fmt: skip
    path = fig_dir(dataset, model) / "risk_map.html"
    m.save(str(path))
    return f"{path} ({title})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="gwnet")
    ap.add_argument("--risk-only", action="store_true")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--issue-time")
    a = ap.parse_args()
    if not a.risk_only:
        print(json.dumps(learned_graph(a.dataset, a.model), indent=2))
    print(risk_map(a.dataset, a.model, a.horizon, a.issue_time))
