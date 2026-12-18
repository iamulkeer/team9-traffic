"""Stacked congestion probability: a LightGBM classifier on top of the GNN forecast.

The default p_congested (gnn.congestion.Calibrator) only thresholds the GNN speed forecast.
The team's LightGBM baseline instead learns the congestion label directly from recent speeds
and the calendar, and wins on PR-AUC although its speed forecast is worse. The stack combines
both: one classifier (horizon step is a feature) whose inputs are the GNN forecast trajectory
plus context features that are all computable from the 12-step input window, so batch export
and the live gnn.predict use exactly the same features.

Fitted on the validation split only (the GNN never trained on it, val was only used for early
stopping); the last 20% of validation time is held out for early stopping of the classifier.

    python -m gnn.stack --dataset metr-la --model gwnet          # fit + evaluate on test
Writes into the run folder: stack.txt (LightGBM model), stack_table.npy (calendar table),
prob_stack_test.npz; and outputs/gnn/<ds>/analysis/stack_<model>.csv (test metrics with 95%
day-block bootstrap intervals for the PR-AUC gap to LightGBM).

This is the default p_congested of gnn.export, gnn.viz and gnn.predict whenever a run has a
fitted stack (GNN_PROBA=calibrated, --proba calibrated or proba="calibrated" select the
forecast-only probability instead).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import OUT_LEN, REPORT_STEPS, extras_dir, outputs_root, run_dir

FEATURES = [
    "step", "pred_h", "z_h", "pred_min_to_h", "pred_mean_to_h", "pred_slope",
    "speed_now", "speed_15min_ago", "speed_60min_mean", "neighbour_speed_now",
    "congested_now", "hist_freq", "threshold", "freeflow", "tod", "dow",
]  # fmt: skip
SLOTS = 7 * 24 * 12  # 5-minute slots in a week
LGB_PARAMS = dict(
    n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_samples=200,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1,
)  # fmt: skip


# ------------------------------------------------------------------ calendar
def slot_from_channels(tod, dow, plus_min=0) -> np.ndarray:
    """Week slot (Monday 00:00 = 0) from the tod / dow channels (fractions of a day / week)."""
    minutes = np.rint(np.asarray(tod, np.float64) * 1440).astype(np.int64) + plus_min
    day = np.rint(np.asarray(dow, np.float64) * 7).astype(np.int64) + minutes // 1440
    return (day % 7) * 288 + (minutes % 1440) // 5


def calendar_table(ds) -> np.ndarray:
    """[SLOTS, N] smoothed share of training time steps congested at each week slot."""
    names = list(ds.meta["feature_names"])
    end = ds.splits["train"][1]
    x = np.asarray(ds.X[:end, 0])
    slot = slot_from_channels(x[:, names.index("tod")], x[:, names.index("dow")])
    lab = np.asarray(ds.labels[:end])
    num, den = np.zeros((SLOTS, lab.shape[1])), np.zeros((SLOTS, lab.shape[1]))
    np.add.at(num, slot, lab == 1)
    np.add.at(den, slot, lab >= 0)
    return ((num + 0.5) / (den + 1.0)).astype(np.float32)


# ------------------------------------------------------------------ features
def _ffill(sp: np.ndarray) -> np.ndarray:
    """Forward fill along the window axis (1); 0 stays where nothing was observed yet."""
    out = sp.astype(np.float32, copy=True)
    for i in range(1, out.shape[1]):
        m = out[:, i] == 0
        out[:, i][m] = out[:, i - 1][m]
    return out


class Context:
    """Per-sensor constants the features need (from the dataset and the run's calibration)."""

    def __init__(self, ds, sigma: np.ndarray, table: np.ndarray):
        self.names = list(ds.meta["feature_names"])
        self.thr = np.asarray(ds.congestion["threshold"], np.float32)
        self.ff = np.asarray(ds.congestion["freeflow"], np.float32)
        a = np.asarray(ds.adj, np.float32).copy()
        np.fill_diagonal(a, 0)
        self.adj = a / np.maximum(a.sum(1, keepdims=True), 1e-6)
        self.sigma, self.table = np.asarray(sigma, np.float32), table


def window_features(ctx: Context, xw: np.ndarray, pred: np.ndarray, step: int) -> np.ndarray:
    """xw [S, 12, N, F] raw input window, pred [S, 12, N] GNN forecast -> [S*N, len(FEATURES)]."""
    S, _, N = pred.shape
    h = step - 1
    sp = _ffill(np.asarray(xw[..., ctx.names.index("speed")], np.float32))
    now = sp[:, -1]
    known = sp > 0
    mean60 = np.where(known.any(1), (sp * known).sum(1) / np.maximum(known.sum(1), 1), 0.0)
    tod = np.asarray(xw[:, -1, 0, ctx.names.index("tod")])
    dow = np.asarray(xw[:, -1, 0, ctx.names.index("dow")])
    slot = slot_from_channels(tod, dow, plus_min=5 * step)  # target time = last input + step
    rep = lambda v: np.repeat(np.asarray(v, np.float32)[:, None], N, 1)  # noqa: E731
    cols = [
        np.full((S, N), step, np.float32),
        pred[:, h],
        np.clip((ctx.thr[None] - pred[:, h]) / ctx.sigma[h][None], -10, 10),
        pred[:, : h + 1].min(1),
        pred[:, : h + 1].mean(1),
        pred[:, h] - now,
        now,
        sp[:, -4],
        mean60,
        now @ ctx.adj.T,
        ((now > 0) & (now < ctx.thr[None])).astype(np.float32),
        ctx.table[slot],
        np.broadcast_to(ctx.thr, (S, N)),
        np.broadcast_to(ctx.ff, (S, N)),
        rep((slot % 288) / 288),
        rep(slot // 288),
    ]
    return np.stack([np.asarray(c, np.float32) for c in cols], -1).reshape(S * N, -1)


def windows(ds, origins) -> np.ndarray:
    """[S, 12, N, F] raw input windows X[t-12:t] for the given origins."""
    return np.asarray(ds.X)[np.asarray(origins)[:, None] + np.arange(-12, 0)[None, :]]


# ------------------------------------------------------------------ model
class Stack:
    def __init__(self, booster=None, table=None):
        self.booster, self.table = booster, table

    def fit(self, ds, cal, pred_val, origins_val, max_rows=2_400_000, seed=0) -> Stack:
        import lightgbm as lgb

        rng = np.random.default_rng(seed)
        self.table = calendar_table(ds)
        ctx = Context(ds, cal.sigma, self.table)
        lab = np.asarray(ds.labels)
        n_fit = int(0.8 * len(origins_val))  # time-ordered: last 20% for early stopping
        per_step = max(1, max_rows // (OUT_LEN * ds.N))
        parts = {"fit": [], "stop": []}
        for step in range(1, OUT_LEN + 1):
            for name, idx in (
                ("fit", np.arange(n_fit)),
                ("stop", np.arange(n_fit, len(origins_val))),
            ):
                take = per_step if name == "fit" else max(1, per_step // 4)
                if len(idx) > take:
                    idx = np.sort(rng.choice(idx, take, replace=False))
                o = origins_val[idx]
                X = window_features(ctx, windows(ds, o), pred_val[idx], step)
                y = lab[o + step - 1].reshape(-1)
                parts[name].append((X[y >= 0], y[y >= 0] == 1))
        Xf, yf = (np.concatenate(v) for v in zip(*parts["fit"], strict=True))
        Xs, ys = (np.concatenate(v) for v in zip(*parts["stop"], strict=True))
        clf = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS)
        if 0 < yf.sum() < len(yf) and 0 < ys.sum() < len(ys):
            clf.fit(Xf, yf, eval_set=[(Xs, ys)], feature_name=FEATURES,
                    callbacks=[lgb.early_stopping(50, verbose=False)])  # fmt: skip
        else:  # tiny / mock data without both classes: a few trees, no early stopping
            clf.set_params(n_estimators=5, min_child_samples=1)
            clf.fit(np.concatenate([Xf, Xs]), np.concatenate([yf, ys]), feature_name=FEATURES)
        self.booster = clf.booster_
        return self

    def predict_proba(self, ds_or_ctx, cal_sigma, xw, pred, steps=None) -> np.ndarray:
        """xw [S, 12, N, F], pred [S, 12, N] -> P(congested) [S, len(steps), N]."""
        ctx = (
            ds_or_ctx
            if isinstance(ds_or_ctx, Context)
            else Context(ds_or_ctx, cal_sigma, self.table)
        )
        steps = list(steps or range(1, OUT_LEN + 1))
        S, _, N = pred.shape
        out = np.empty((S, len(steps), N), np.float32)
        for i, step in enumerate(steps):
            out[:, i] = self.booster.predict(window_features(ctx, xw, pred, step)).reshape(S, N)
        return out

    def save(self, rdir: Path) -> None:
        self.booster.save_model(str(Path(rdir) / "stack.txt"))
        np.save(Path(rdir) / "stack_table.npy", self.table)

    @classmethod
    def load(cls, rdir: Path) -> Stack:
        import lightgbm as lgb

        return cls(lgb.Booster(model_file=str(Path(rdir) / "stack.txt")),
                   np.load(Path(rdir) / "stack_table.npy"))  # fmt: skip

    @staticmethod
    def exists(rdir: Path) -> bool:
        return (Path(rdir) / "stack.txt").exists() and (Path(rdir) / "stack_table.npy").exists()


def test_probabilities(ds, rdir: Path, stack: Stack, steps=REPORT_STEPS, chunk=2000) -> np.ndarray:
    """P(congested) [S, len(steps), N] on the test split, cached in prob_stack_test.npz."""
    from .congestion import Calibrator

    cal = Calibrator.load(rdir / "calibration.npz")
    z = np.load(rdir / "pred_test.npz")
    o, pred = z["origins"], z["pred"].astype(np.float32)
    ctx = Context(ds, cal.sigma, stack.table)
    out = np.concatenate([stack.predict_proba(ctx, None, windows(ds, o[i : i + chunk]),
                                              pred[i : i + chunk], steps)
                          for i in range(0, len(o), chunk)])  # fmt: skip
    np.savez_compressed(rdir / "prob_stack_test.npz", prob=out.astype(np.float16), origins=o,
                        steps=np.asarray(steps))  # fmt: skip
    return out


def resolve_proba(rdir: Path, proba: str | None = None) -> str:
    """The variant to use for a run: an explicit request must exist; the default (GNN_PROBA,
    "stack") falls back to "calibrated" when no stack was fitted for this run."""
    from .data import default_proba

    p = proba or default_proba()
    if p not in ("stack", "calibrated"):
        raise ValueError(f"unknown p_congested variant {p!r} (stack | calibrated)")
    if p == "stack" and not Stack.exists(rdir):
        if proba:
            raise FileNotFoundError(f"no stack in {rdir}: run python -m gnn.stack first")
        print(f"{rdir}: no fitted stack, using the calibrated probability", flush=True)
        return "calibrated"
    return p


def load_test_prob(ds, rdir: Path, proba: str | None = None):
    """(variant, origins, prob [S, H, N], steps) of the test split for the chosen variant."""
    rdir = Path(rdir)
    variant = resolve_proba(rdir, proba)
    if variant == "stack":
        f = rdir / "prob_stack_test.npz"
        z = np.load(f) if f.exists() else None
        if z is None or list(z["steps"]) != list(REPORT_STEPS):
            test_probabilities(ds, rdir, Stack.load(rdir))
            z = np.load(f)
        return variant, z["origins"], z["prob"].astype(np.float32), list(z["steps"])
    z = np.load(rdir / "prob_test.npz")
    return variant, z["origins"], z["prob"].astype(np.float32), list(range(1, OUT_LEN + 1))


# ------------------------------------------------------------------ fit + evaluate
def run(dataset: str, model: str, seed: int = 0) -> pd.DataFrame:
    from data_etl.dataset import load
    from eval.forecast_io import frame_to_arrays
    from eval.forecast_metrics import congestion_metrics, precision_at_k

    from .analysis import SortedScores, day_index
    from .congestion import Calibrator, congested_now, forward_fill

    ds = load(dataset)
    rdir = run_dir(dataset, model)
    cal = Calibrator.load(rdir / "calibration.npz")
    zv = np.load(rdir / "pred_val.npz")
    assert np.array_equal(zv["origins"], ds.origins("val"))
    stack = Stack().fit(ds, cal, zv["pred"].astype(np.float32), zv["origins"], seed=seed)
    stack.save(rdir)
    imp = pd.Series(stack.booster.feature_importance("gain"), FEATURES).sort_values()[::-1]
    print(f"stack {model} {dataset}: {stack.booster.current_iteration()} trees, top features "
          f"{', '.join(imp.index[:6])}", flush=True)  # fmt: skip

    p_stack = test_probabilities(ds, rdir, stack)
    o = ds.origins("test")
    p_cal = np.load(rdir / "prob_test.npz")["prob"].astype(np.float32)[
        :, [s - 1 for s in REPORT_STEPS]
    ]
    base = pd.read_parquet(outputs_root() / "baselines" / dataset / "forecast.parquet")
    lgbm = base[(base["model"] == "lightgbm") & (base["split"] == "test")]
    _, p_lgbm = frame_to_arrays(lgbm, ds.issue_times(o), ds.sensor_ids,
                                tuple(5 * s for s in REPORT_STEPS))  # fmt: skip
    now = congested_now(ds, o, forward_fill(np.asarray(ds.X[..., 0])))
    day, n_days = day_index(ds.issue_times(o))
    rng = np.random.default_rng(seed)
    draws = np.stack([np.bincount(rng.integers(0, n_days, n_days), minlength=n_days)
                      for _ in range(500)]).astype(np.float64)  # fmt: skip
    lab_all = np.asarray(ds.labels)
    rows = []
    for i, step in enumerate(REPORT_STEPS):
        lt = lab_all[o + step - 1]
        known = lt >= 0
        dk = np.broadcast_to(day[:, None], lt.shape)[known]
        variants = {f"{model}+stack": p_stack[:, i], model: p_cal[:, i], "lightgbm": p_lgbm[:, i]}
        sc = {k: SortedScores(v[known], lt[known] == 1, dk) for k, v in variants.items()}
        ref = congestion_metrics(lt, p_lgbm[:, i])["PR_AUC"]
        for name, pv in variants.items():
            r = congestion_metrics(lt, pv)
            row = {"model": name, "horizon_min": 5 * step, "PR_AUC": r["PR_AUC"],
                   "AUROC": r["AUROC"], "F1": r["F1"], "Brier": r["Brier"],
                   "P@10": precision_at_k(lt, pv),
                   "onset_PR_AUC": congestion_metrics(np.where(~now, lt, -1), pv)["PR_AUC"]}  # fmt: skip
            if name != "lightgbm":
                d = np.array([sc[name].pr_auc(w) - sc["lightgbm"].pr_auc(w) for w in draws])
                row.update(dPR_AUC_vs_lgbm=row["PR_AUC"] - ref, dPR_AUC_lo=np.nanquantile(d, 0.025),
                           dPR_AUC_hi=np.nanquantile(d, 0.975))  # fmt: skip
            rows.append(row)
    res = pd.DataFrame(rows)
    out = extras_dir(dataset) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"stack_{model}.csv", index=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="gwnet")
    a = ap.parse_args()
    print(run(a.dataset, a.model).round(4).to_string(index=False))
