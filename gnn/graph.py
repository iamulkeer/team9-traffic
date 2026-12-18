"""Normalized graph matrices for the GNNs, built from the contract adjacency (graph.npz `adj`,
Gaussian kernel of road distance, directed)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

# ---------------------------------------------------------------- normalizations


def symmetrize(adj: np.ndarray) -> np.ndarray:
    """Undirected version: element-wise max of A and A^T."""
    return np.maximum(adj, adj.T)


def transition_matrix(adj: np.ndarray) -> np.ndarray:
    """Row-normalized random-walk matrix D^-1 A (rows of isolated nodes stay zero)."""
    d = adj.sum(axis=1)
    d_inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    return (d_inv[:, None] * adj).astype(np.float32)


def scaled_laplacian(adj: np.ndarray) -> np.ndarray:
    """L~ = 2 L / lambda_max - I with L = I - D^-1/2 A D^-1/2 (A symmetric). Used by STGCN's Chebyshev conv."""
    a = symmetrize(adj).astype(np.float64)
    np.fill_diagonal(a, 0.0)
    d = a.sum(axis=1)
    d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
    lap = np.eye(len(a)) - d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :]
    lam_max = eigsh(sp.csr_matrix(lap), k=1, which="LM", return_eigenvectors=False)[0]
    return (2.0 * lap / lam_max - np.eye(len(a))).astype(np.float32)


def cheb_polynomials(l_tilde: np.ndarray, k: int) -> np.ndarray:
    """Chebyshev polynomials T_0..T_{k-1} of the scaled Laplacian -> [k, N, N]."""
    n = l_tilde.shape[0]
    polys = [np.eye(n, dtype=np.float32), l_tilde.astype(np.float32)]
    for _ in range(2, k):
        polys.append(2 * l_tilde @ polys[-1] - polys[-2])
    return np.stack(polys[:k]).astype(np.float32)


def gwnet_supports(adj: np.ndarray) -> list[np.ndarray]:
    """Graph WaveNet 'doubletransition' supports [D_out^-1 A, D_in^-1 A^T], exactly as in the reference
    implementation (nnzhan/Graph-WaveNet). They are applied as ``einsum('ncvl,vw->ncwl', x, P)``.
    """
    return [transition_matrix(adj), transition_matrix(adj.T)]
