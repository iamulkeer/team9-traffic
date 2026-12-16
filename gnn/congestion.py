"""Calibrated congestion probability from the GNN speed forecast, plus the Part 4 congestion analysis.

Labels and thresholds are the contract ones (labels.npy, congestion.json):
congested = speed < 0.6 x free-flow (p85 of train speeds), -1 = unknown.

Probability: z = (threshold - predicted speed) / sigma[step, sensor], sigma = the model's
validation MAE for that step and sensor; an isotonic regression per step, fitted on the
validation split, maps z to P(congested). All 12 steps, so gnn.predict can return [12, N].

Analysis (report only, not exported): at 15/30/45/60 min, on all roads and on "onset" cases
(road not congested at issue time), compared with persistence and historical frequency, and a
"+prior" variant (logistic regression on z, the calendar frequency and congested-now).

    python -m gnn.congestion --dataset metr-la --model gwnet
Writes into the run folder: calibration.npz, prob_{val,test}.npz, congestion_metrics.json,
reliability_test.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from data_etl.dataset import TrafficDataset, load

from .data import OUT_LEN, REPORT_STEPS, run_dir

TOP_K = 10


# ------------------------------------------------------------------ targets
def forward_fill(speed: np.ndarray) -> np.ndarray:
    out = np.array(speed, dtype=np.float32, copy=True)
    for t in range(1, len(out)):
        m = out[t] == 0
        out[t, m] = out[t - 1, m]
    return out


def target_labels(ds: TrafficDataset, origins: np.ndarray) -> np.ndarray:
    """[S, 12, N] int8 labels at the 12 target steps (1 / 0 / -1 unknown)."""
    idx = origins[:, None] + np.arange(OUT_LEN)[None, :]
    return np.asarray(ds.labels)[idx]


def congested_now(ds: TrafficDataset, origins: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """[S, N] bool: last observed speed (forward-filled) at issue time is below threshold."""
    thr = np.asarray(ds.congestion["threshold"], np.float32)
    now = filled[origins - 1]
    return (now > 0) & (now < thr[None, :])


# ------------------------------------------------------------------ probability model
class Calibrator:
    """z = (thr - pred) / sigma[h, n] -> isotonic P(congested), one curve per step h."""

    def fit(self, pred: np.ndarray, y: np.ndarray, lab: np.ndarray, thr: np.ndarray) -> Calibrator:
        """pred, y [S, H, N] (y raw speed, 0 = missing), lab [S, H, N] in {1, 0, -1}."""
        err = np.where(y > 0, np.abs(pred - y), np.nan)
        sigma = np.nanmean(err, axis=0)
        sigma = np.where(np.isfinite(sigma), sigma, np.nanmean(sigma))
        self.sigma = np.maximum(sigma, 0.5).astype(np.float32)  # [H, N]
        self.thr = np.asarray(thr, np.float32)
        z = self.score(pred)
        self.knots = []
        for h in range(pred.shape[1]):
            m = lab[:, h] >= 0
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(z[:, h][m], (lab[:, h][m] == 1).astype(float))
            self.knots.append(
                (iso.X_thresholds_.astype(np.float32), iso.y_thresholds_.astype(np.float32))
            )
        return self

    def score(self, pred: np.ndarray) -> np.ndarray:
        return (self.thr[None, None, :] - pred) / self.sigma[None]

    def predict_proba(self, pred: np.ndarray) -> np.ndarray:
        """pred [S, H, N] -> P(congested) [S, H, N]."""
        z = self.score(pred)
        out = np.empty_like(z, dtype=np.float32)
        for h, (kx, ky) in enumerate(self.knots):
            out[:, h] = np.interp(z[:, h], kx, ky)
        return out

    def save(self, path: Path) -> None:
        knots = {f"x_{h}": kx for h, (kx, _) in enumerate(self.knots)}
        knots.update({f"y_{h}": ky for h, (_, ky) in enumerate(self.knots)})
        np.savez_compressed(path, sigma=self.sigma, threshold=self.thr, **knots)

    @classmethod
    def load(cls, path: Path) -> Calibrator:
        z = np.load(path)
        c = cls()
        c.sigma, c.thr = z["sigma"], z["threshold"]
        c.knots = [(z[f"x_{h}"], z[f"y_{h}"]) for h in range(len(c.sigma))]
        return c


# ------------------------------------------------------------------ baselines / prior
def week_slot(ts) -> np.ndarray:
    ts = np.asarray(ts, dtype="datetime64[ns]")
    return ((ts - ts.astype("datetime64[W]")) // np.timedelta64(5, "m")).astype(np.int64)


def historical_frequency_table(ds: TrafficDataset) -> np.ndarray:
    """[2016 week slots, N]: smoothed share of training weeks congested at that slot."""
    end = ds.splits["train"][1]
    lab = np.asarray(ds.labels[:end])
    slot = week_slot(ds.timestamps[:end])
    num = np.zeros((7 * 24 * 12, lab.shape[1]))
    den = np.zeros_like(num)
    np.add.at(num, slot, lab == 1)
    np.add.at(den, slot, lab >= 0)
    return ((num + 0.5) / (den + 1.0)).astype(np.float32)


def historical_frequency(ds, table, origins, steps) -> np.ndarray:
    idx = origins[:, None] + np.asarray(steps)[None, :] - 1
    return table[week_slot(ds.timestamps)[idx]]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class PriorStack:
    """'+prior' variant: logistic regression on [z, logit(historical freq), congested_now]."""

    def __init__(self, cal: Calibrator, steps):
        self.cal, self.steps = cal, list(steps)

    def _x(self, pred, hist, now, i):
        z = np.clip(self.cal.score(pred)[:, self.steps[i] - 1], -10, 10)
        return np.stack(
            [z.ravel(), _logit(hist[:, i]).ravel(), np.broadcast_to(now, z.shape).ravel()], axis=1
        ).astype(np.float32)

    def fit(self, pred, lab, hist, now) -> PriorStack:
        from sklearn.linear_model import LogisticRegression

        self.lr = []
        for i, s in enumerate(self.steps):
            m = (lab[:, s - 1] >= 0).ravel()
            x, y = self._x(pred, hist, now, i)[m], lab[:, s - 1].ravel()[m] == 1
            # a split without both classes (tiny / mock data): constant probability
            self.lr.append(LogisticRegression(max_iter=200).fit(x, y) if 0 < y.sum() < len(y)
                           else float(y.mean()) if len(y) else 0.0)  # fmt: skip
        return self

    def predict_proba(self, pred, hist, now) -> np.ndarray:
        out = np.empty((pred.shape[0], len(self.steps), pred.shape[2]), np.float32)
        for i, lr in enumerate(self.lr):
            if isinstance(lr, float):
                out[:, i] = lr
            else:
                x = self._x(pred, hist, now, i)
                out[:, i] = lr.predict_proba(x)[:, 1].reshape(out[:, i].shape)
        return out


# ------------------------------------------------------------------ scoring
def precision_at_k(prob, label, cand, k=TOP_K) -> float:
    """Mean precision of the top k candidates over issue times with >= 1 true positive."""
    p = np.where(cand, prob, -np.inf)
    top = np.argsort(-p, axis=1, kind="stable")[:, :k]
    hit = np.take_along_axis(label & cand, top, axis=1)
    ok = np.take_along_axis(cand, top, axis=1)
    prec = hit.sum(1) / np.maximum(ok.sum(1), 1)
    has_pos = (label & cand).any(1)
    return float(prec[has_pos].mean()) if has_pos.any() else float("nan")


def score_set(prob, label, mask, thr_f1) -> dict:
    p, lab = prob[mask].astype(np.float64), label[mask]
    out = {"n": int(mask.sum()), "base_rate": float(lab.mean())}
    if lab.any() and (~lab).any():
        out["pr_auc"] = float(average_precision_score(lab, p))
        out["roc_auc"] = float(roc_auc_score(lab, p))
    out["brier"] = float(brier_score_loss(lab, np.clip(p, 0, 1)))
    yhat = p >= thr_f1
    tp, fp, fn = (yhat & lab).sum(), (yhat & ~lab).sum(), (~yhat & lab).sum()
    out["f1"] = float(2 * tp / max(2 * tp + fp + fn, 1))
    out["precision_at_k"] = precision_at_k(prob, label, mask)
    return out


def best_f1_threshold(prob, label, mask) -> float:
    p, lab = prob[mask], label[mask]
    best, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        yhat = p >= t
        tp, fp, fn = (yhat & lab).sum(), (yhat & ~lab).sum(), (~yhat & lab).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best:
            best, best_t = f1, float(t)
    return best_t


def reliability_plot(prob, lab, path: Path, title: str, steps=REPORT_STEPS) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    bins = np.linspace(0, 1, 11)
    for s in steps:
        m = lab[:, s - 1] >= 0
        p, y = prob[:, s - 1][m], lab[:, s - 1][m] == 1
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        keep = [b for b in range(10) if (idx == b).sum() > 50]
        ax.plot([p[idx == b].mean() for b in keep], [y[idx == b].mean() for b in keep], "o-",
                label=f"{5 * s} min")  # fmt: skip
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("predicted congestion probability")
    ax.set_ylabel("observed congestion frequency")
    ax.set_title(title, fontsize=10)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ main
def run(dataset: str, model: str, rdir: Path | None = None) -> dict:
    rdir = Path(rdir) if rdir else run_dir(dataset, model)
    ds = load(dataset)
    thr = np.asarray(ds.congestion["threshold"], np.float32)
    filled = forward_fill(np.asarray(ds.X[..., 0]))
    table = historical_frequency_table(ds)
    data = {}
    for split in ("val", "test"):
        z = np.load(rdir / f"pred_{split}.npz")
        o = z["origins"]
        assert np.array_equal(o, ds.origins(split)), "predictions do not match the contract split"
        y = np.asarray(ds.X[..., 0])[o[:, None] + np.arange(OUT_LEN)[None, :]]
        data[split] = {
            "o": o,
            "pred": z["pred"].astype(np.float32),
            "y": y,
            "lab": target_labels(ds, o),
            "now": congested_now(ds, o, filled),
            "hist": historical_frequency(ds, table, o, REPORT_STEPS),
        }
    v, t = data["val"], data["test"]
    cal = Calibrator().fit(v["pred"], v["y"], v["lab"], thr)
    cal.save(rdir / "calibration.npz")
    stack = PriorStack(cal, REPORT_STEPS).fit(v["pred"], v["lab"], v["hist"], v["now"])
    for split, d in data.items():
        d["prob"] = cal.predict_proba(d["pred"])
        np.savez_compressed(
            rdir / f"prob_{split}.npz", prob=d["prob"].astype(np.float16), origins=d["o"]
        )

    cols = [s - 1 for s in REPORT_STEPS]

    def methods(d):
        return {
            model: d["prob"][:, cols],
            f"{model}+prior": stack.predict_proba(d["pred"], d["hist"], d["now"]),
            "persistence": np.repeat(d["now"][:, None, :], len(cols), 1).astype(np.float32),
            "historical_freq": d["hist"],
        }

    mv, mt = methods(v), methods(t)
    res = {"dataset": dataset, "model": model, "definition": ds.congestion.get("rule"),
           "top_k": TOP_K, "test": {}}  # fmt: skip
    for name in mt:
        res["test"][name] = {}
        for i, s in enumerate(REPORT_STEPS):
            lv, lt = v["lab"][:, s - 1], t["lab"][:, s - 1]
            f1_thr = best_f1_threshold(mv[name][:, i], lv == 1, lv >= 0)
            known = lt >= 0
            res["test"][name][5 * s] = {
                "all": score_set(mt[name][:, i], lt == 1, known, f1_thr),
                "onset": score_set(mt[name][:, i], lt == 1, known & ~t["now"], f1_thr),
                "f1_threshold_from_val": f1_thr,
            }
    (rdir / "congestion_metrics.json").write_text(json.dumps(res, indent=1))
    reliability_plot(t["prob"], t["lab"], rdir / "reliability_test.png",
                     f"{model} {dataset}: calibration on test")  # fmt: skip
    return res


def print_summary(res: dict) -> None:
    print(f"{res['model']} {res['dataset']}  ({res['definition']}, k={res['top_k']})")
    for subset in ("all", "onset"):
        print(f"  [{subset}]  PR-AUC / F1 / Brier / P@k")
        for name, by_h in res["test"].items():
            cells = [
                f"{h}m {r[subset].get('pr_auc', np.nan):.3f} {r[subset]['f1']:.3f} "
                f"{r[subset]['brier']:.4f} {r[subset]['precision_at_k']:.3f}"
                for h, r in by_h.items()
            ]
            print(f"    {name:16s} " + " | ".join(cells))
        first = next(iter(res["test"].values()))
        print(
            "    base rate        "
            + " | ".join(f"{h}m {r[subset]['base_rate']:.3f}" for h, r in first.items())
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt-dir")
    a = ap.parse_args()
    print_summary(run(a.dataset, a.model, a.ckpt_dir))
