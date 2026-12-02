"""Part 4 - Graph neural networks (STGCN / Graph WaveNet / DCRNN). Contract v1."""

from __future__ import annotations

import numpy as np


def predict(
    x_hist: np.ndarray, adj: np.ndarray, dataset: str = "baku-sim", model: str = "gwnet"
) -> dict:
    """x_hist [12, N, F], adj [N, N] -> {"y_pred": [12, N], "p_congested": [12, N]}.
    p_congested at 15-60 min is also exported for the Part 5 RL state.
    """
    raise NotImplementedError("Part 4: gnn.predict not implemented yet")
