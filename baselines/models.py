"""HA, SARIMA and LightGBM forecasters. All return y_pred [S, H, N] for the given origins.

Origin t: inputs X[t-12:t], targets X[t : t+12]; horizon step k (1..12) -> index t+k-1.
"""

from __future__ import annotations

import warnings

import numpy as np
from joblib import Parallel, delayed

from data_etl.dataset import TrafficDataset

from .common import ha_profile, slots

ALL_STEPS = tuple(range(1, 13))


# ------------------------------------------------------------------ Persistence
class Persistence:
    """Last observed speed repeated across all horizons (falls back to recent valid / freeflow)."""

    name = "persistence"

    def fit(self, ds: TrafficDataset):
        self.x = np.asarray(ds.X[..., 0], np.float32)
        self.freeflow = np.asarray(ds.congestion["freeflow"], np.float32)
        return self

    def predict(self, origins, steps=ALL_STEPS):
        t = np.asarray(origins)
        last = self.x[t - 1].copy()
        for lag in range(2, 13):
            miss = last <= 0
            if not miss.any():
                break
            prev = self.x[np.maximum(0, t - lag)]
            last = np.where(miss & (prev > 0), prev, last)
        last = np.where(last > 0, last, self.freeflow[None, :])
        return np.repeat(last[:, None, :], len(steps), axis=1).astype(np.float32)


# ------------------------------------------------------------------ HA
class HistoricalAverage:
    """Mean speed of the same time-of-week slot in TRAIN (ignores recent history)."""

    name = "ha"

    def fit(self, ds: TrafficDataset):
        self.ds = ds
        self.prof = ha_profile(
            ds.X[..., 0], ds.timestamps, ds.splits["train"][1], ds.meta["freq_min"]
        )
        self.slot = slots(ds.timestamps, ds.meta["freq_min"])
        return self

    def predict(self, origins, steps=ALL_STEPS):
        idx = np.asarray(origins)[:, None] + np.asarray(steps)[None, :] - 1
        return self.prof[self.slot[idx]]  # [S,H,N]


# ------------------------------------------------------------------ SARIMA
def _fit_arma(resid, order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = SARIMAX(resid, order=order, trend="n").fit(disp=False, maxiter=50)
            ar = np.asarray(res.arparams if order[0] else [], float)
            ma = np.asarray(res.maparams if order[2] else [], float)
            return ar, ma
        except Exception:  # noqa: BLE001 - fall back to "no dynamics" for this sensor
            return np.zeros(order[0]), np.zeros(order[2])


class SARIMA:
    """Seasonal ARIMA with deterministic weekly seasonality.

    speed_t = HA_weekly_profile(slot_t) + r_t,   r_t ~ ARMA(p, q)  (statsmodels SARIMAX).
    A full seasonal SARIMA with s = 288 (daily) or 2016 (weekly) is computationally infeasible
    for 207-325 sensors; removing the weekly profile is the standard equivalent.
    ARMA is fitted per sensor on the last `fit_weeks` of TRAIN; forecasts for every test origin
    are then produced exactly and vectorised (filter innovations, then the ARMA recursion).
    Supports p <= 2, q <= 1 in the vectorised forecast.
    """

    name = "sarima"

    def __init__(self, order=(2, 0, 1), fit_weeks=4, n_jobs=-1):
        assert order[0] <= 2 and order[2] <= 1 and order[1] == 0
        self.order, self.fit_weeks, self.n_jobs = order, fit_weeks, n_jobs

    def fit(self, ds: TrafficDataset):
        self.ha = HistoricalAverage().fit(ds)
        x = np.asarray(ds.X[..., 0], np.float64)
        base = self.ha.prof[self.ha.slot]  # [T,N]
        self.resid = np.where(x > 0, x - base, 0.0)  # missing -> residual 0
        tr_end = ds.splits["train"][1]
        start = max(0, tr_end - self.fit_weeks * 7 * 1440 // ds.meta["freq_min"])
        params = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_arma)(self.resid[start:tr_end, n], self.order) for n in range(ds.N)
        )
        p, q = self.order[0], self.order[2]
        self.ar = np.array([np.pad(a, (0, 2 - p)) for a, _ in params])  # [N,2]
        self.ma = np.array([np.pad(m, (0, 1 - q)) for _, m in params])  # [N,1]
        return self

    def predict(self, origins, steps=ALL_STEPS):
        from scipy.signal import lfilter

        r = self.resid
        N = r.shape[1]
        eps = np.empty_like(r)
        for n in range(N):  # innovations: (1 - a1 L - a2 L^2) r = (1 + m L) eps
            a1, a2 = self.ar[n]
            eps[:, n] = lfilter([1.0, -a1, -a2], [1.0, self.ma[n, 0]], r[:, n])
        t = np.asarray(origins)
        a1, a2, m = self.ar[:, 0], self.ar[:, 1], self.ma[:, 0]
        H = max(steps)
        f = np.empty((len(t), H, N))
        f[:, 0] = a1 * r[t - 1] + a2 * r[t - 2] + m * eps[t - 1]
        if H > 1:
            f[:, 1] = a1 * f[:, 0] + a2 * r[t - 1]
        for k in range(2, H):
            f[:, k] = a1 * f[:, k - 1] + a2 * f[:, k - 2]
        base = self.ha.predict(t, tuple(range(1, H + 1)))
        y = base + f
        return y[:, [s - 1 for s in steps]].astype(np.float32)


# ------------------------------------------------------------------ LightGBM
class LightGBMLags:
    """Global LightGBM on lag features, one model per horizon step.

    Features per (origin, sensor): 12 speed lags (0 -> NaN), HA at target slot, HA now,
    target time-of-day / day-of-week, graph-neighbour mean of last speed, sensor id (categorical).
    """

    name = "lightgbm"

    def __init__(self, steps=(3, 6, 9, 12), max_train_rows=600_000, seed=0, **lgb_params):
        self.steps, self.max_rows, self.seed = steps, max_train_rows, seed
        self.params = dict(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.9,
            verbose=-1,
        )
        self.params.update(lgb_params)

    def fit(self, ds: TrafficDataset):
        import lightgbm as lgb

        self.ds = ds
        self.ha = HistoricalAverage().fit(ds)
        self.x = np.asarray(ds.X[..., 0], np.float32)
        self.labels = np.asarray(ds.labels)
        extra = [i for i, f in enumerate(ds.feature_names) if f not in ("speed", "tod", "dow")]
        self.extra = np.asarray(ds.X[..., extra], np.float32) if extra else None  # flow, occupancy
        a = np.asarray(ds.adj, np.float32).copy()
        np.fill_diagonal(a, 0)
        self.adj = a
        rng = np.random.default_rng(self.seed)
        tr = ds.origins("train")
        n_orig = max(1, min(len(tr), self.max_rows // ds.N))
        tr = np.sort(rng.choice(tr, n_orig, replace=False))
        va = ds.origins("val")
        va = va[:: max(1, len(va) // 1000)]
        self.models, self.clfs = {}, {}
        for k in self.steps:
            Xtr, ytr = self._xy(tr, k)
            Xva, yva = self._xy(va, k)
            # congestion classifier on the same features -> p_congested
            Xc, yc = self._xy(tr, k, labels=True)
            if 0 < yc.sum() < len(yc):
                c = lgb.LGBMClassifier(
                    random_state=self.seed, **{**self.params, "n_estimators": 300}
                )
                c.fit(Xc, yc, categorical_feature=[Xc.shape[1] - 1])
                self.clfs[k] = c
            m = lgb.LGBMRegressor(random_state=self.seed, **self.params)
            warnings.filterwarnings("ignore", category=FutureWarning)
            warnings.filterwarnings("ignore", message=".*eval_set.*")
            m.fit(
                Xtr,
                ytr,
                eval_set=[(Xva, yva)],
                eval_metric="l1",
                categorical_feature=[Xtr.shape[1] - 1],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            self.models[k] = m
        return self

    def _features(self, t, k):
        x, N = self.x, self.ds.N
        lags = np.stack([x[t - j] for j in range(1, 13)], axis=-1)  # [S,N,12]
        lags = np.where(lags > 0, lags, np.nan)
        valid = (x[t - 1] > 0).astype(np.float32)  # [S,N]
        num = (valid * x[t - 1]) @ self.adj.T  # sum_m A[n,m] * x_m over valid neighbours
        den = valid @ self.adj.T
        nb = np.where(den > 0, num / np.maximum(den, 1e-6), np.nan)
        ha_t = self.ha.predict(t, (k,))[:, 0]
        ha_now = self.ha.predict(t - 1, (1,))[:, 0]
        ts = self.ds.timestamps[t + k - 1]
        tod = np.asarray(ts.hour * 60 + ts.minute, np.float32)[:, None].repeat(N, 1) / 1440
        dow = np.asarray(ts.day_of_week, np.float32)[:, None].repeat(N, 1)
        sid = np.broadcast_to(np.arange(N, dtype=np.float32), (len(t), N))
        parts = [lags]
        if self.extra is not None:  # last 3 steps of flow / occupancy (Baku-Sim)
            e = np.stack([self.extra[t - j] for j in range(1, 4)], axis=-1)  # [S,N,E,3]
            parts.append(e.reshape(len(t), N, -1))
        parts.append(np.stack([ha_t, ha_now, tod, dow, nb, sid], axis=-1))
        feats = np.concatenate(parts, axis=-1)  # sensor id stays the LAST column
        return feats.reshape(-1, feats.shape[-1])

    def _xy(self, t, k, labels=False):
        X = self._features(t, k)
        if labels:
            y = self.labels[t + k - 1].reshape(-1)
            ok = y >= 0
        else:
            y = self.x[t + k - 1].reshape(-1)
            ok = y > 0
        return X[ok], y[ok]

    def predict_proba(self, origins, steps=None):
        """P(congested) [S,H,N] from the per-horizon classifiers (NaN if none was trained)."""
        steps = steps or self.steps
        t = np.asarray(origins)
        out = np.full((len(t), len(steps), self.ds.N), np.nan, np.float32)
        for i, k in enumerate(steps):
            if k in self.clfs:
                p = self.clfs[k].predict_proba(self._features(t, k))[:, 1]
                out[:, i] = p.reshape(len(t), self.ds.N)
        return out

    def predict(self, origins, steps=None):
        steps = steps or self.steps
        t = np.asarray(origins)
        out = np.empty((len(t), len(steps), self.ds.N), np.float32)
        for i, k in enumerate(steps):
            out[:, i] = self.models[k].predict(self._features(t, k)).reshape(len(t), self.ds.N)
        return out


MODELS = {
    "persistence": Persistence,
    "ha": HistoricalAverage,
    "sarima": SARIMA,
    "lightgbm": LightGBMLags,
}
