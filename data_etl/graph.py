"""Road graph helpers: distance matrix -> Gaussian-kernel adjacency (DCRNN style)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def distance_matrix(dist_df: pd.DataFrame, sensor_ids: list[str]) -> np.ndarray:
    """Directed road-distance matrix [N,N] in metres, inf where unknown, 0 on the diagonal.

    dist_df columns: from, to, cost (DCRNN distances_*.csv format).
    """
    idx = {s: i for i, s in enumerate(sensor_ids)}
    n = len(sensor_ids)
    d = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(d, 0.0)
    f = dist_df["from"].astype(str).map(idx)
    t = dist_df["to"].astype(str).map(idx)
    ok = f.notna() & t.notna()
    d[f[ok].astype(int).to_numpy(), t[ok].astype(int).to_numpy()] = dist_df.loc[
        ok, "cost"
    ].to_numpy(dtype=np.float32)
    return d


def gaussian_adjacency(dist: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """W_ij = exp(-(d_ij / sigma)^2), sigma = std of finite distances; W < threshold -> 0."""
    finite = dist[np.isfinite(dist)]
    sigma = float(finite.std()) if finite.size else 1.0
    sigma = sigma if sigma > 0 else 1.0
    with np.errstate(over="ignore"):
        w = np.exp(-np.square(dist / sigma))
    w[~np.isfinite(dist)] = 0.0
    w[w < threshold] = 0.0
    return w.astype(np.float32)


def graph_report(adj: np.ndarray) -> dict:
    """Quick sanity numbers (Part 4 first step: symmetry, connectivity)."""
    from scipy.sparse.csgraph import connected_components

    a = adj > 0
    n_weak, _ = connected_components(a, directed=True, connection="weak")
    n_strong, _ = connected_components(a, directed=True, connection="strong")
    return {
        "N": int(adj.shape[0]),
        "edges_nonzero": int(a.sum() - np.trace(a)),
        "density": float(a.mean()),
        "symmetric": bool(np.allclose(adj, adj.T)),
        "one_way_edge_frac": float((a & ~a.T).sum() / max(a.sum(), 1)),
        "weak_components": int(n_weak),
        "strong_components": int(n_strong),
        "isolated_nodes": int(((a.sum(0) + a.sum(1) - 2 * np.diag(a)) == 0).sum()),
    }
