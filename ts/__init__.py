"""Part 3 - Time-series forecasting (LSTM / GRU / Transformer). Contract v1."""

from __future__ import annotations

import numpy as np


def predict(x_hist: np.ndarray, dataset: str = "baku-sim", model: str = "lstm") -> dict:
    """x_hist [12, N, F] raw units (same channels as X.npy) -> {"y_pred": [12, N],
    "p_congested": [12, N] or None, "q10"/"q90": optional [12, N]}.
    Batch evaluation on a split must be written with eval.forecast_io.arrays_to_frame
    to forecast.parquet with model=lstm|gru|transformer|patchtst.
    """
    raise NotImplementedError("Part 3: ts.predict not implemented yet")
