"""Shared pieces: time-of-week slots and the historical-average profile."""

from __future__ import annotations

import numpy as np
import pandas as pd


def slots(timestamps: pd.DatetimeIndex, freq_min: int = 5) -> np.ndarray:
    """Time-of-week slot index (0 .. 7*24*60/freq - 1)."""
    per_day = 1440 // freq_min
    tod = np.asarray(timestamps.hour * 60 + timestamps.minute) // freq_min
    return np.asarray(timestamps.day_of_week) * per_day + tod


def ha_profile(speed: np.ndarray, timestamps: pd.DatetimeIndex, train_end: int, freq_min=5):
    """Masked mean speed per (time-of-week slot, sensor) over TRAIN. Returns [n_slots, N].

    Fallbacks for empty cells: time-of-day mean -> sensor mean.
    """
    per_day = 1440 // freq_min
    n_slots = 7 * per_day
    s = slots(timestamps[:train_end], freq_min)
    x = np.asarray(speed[:train_end], np.float64)
    valid = x > 0
    N = x.shape[1]
    sums = np.zeros((n_slots, N))
    cnts = np.zeros((n_slots, N))
    np.add.at(sums, s, np.where(valid, x, 0))
    np.add.at(cnts, s, valid)
    prof = np.divide(sums, cnts, out=np.full_like(sums, np.nan), where=cnts > 0)

    tod_sums = sums.reshape(7, per_day, N).sum(0)
    tod_cnts = cnts.reshape(7, per_day, N).sum(0)
    tod = np.divide(tod_sums, tod_cnts, out=np.full_like(tod_sums, np.nan), where=tod_cnts > 0)
    tod_full = np.tile(tod, (7, 1))
    prof = np.where(np.isnan(prof), tod_full, prof)
    sensor_mean = np.nanmean(np.where(valid, x, np.nan), axis=0)
    sensor_mean = np.where(np.isnan(sensor_mean), np.nanmean(sensor_mean), sensor_mean)
    prof = np.where(np.isnan(prof), sensor_mean[None, :], prof)
    return prof.astype(np.float32)
