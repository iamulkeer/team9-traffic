"""CLEAR-MOT (MOTA, MOTP, ID switches, MT/ML) and identity metrics (IDF1) for box tracks.

Small, dependency-free (numpy + scipy) re-implementation of the standard definitions
(Bernardin & Stiefelhagen 2008; Ristani et al. 2016), because py-motmetrics breaks on numpy 2.

Boxes are ``[frame, id, x, y, w, h, ...]`` rows (MOTChallenge text format). Matching: IoU >= 0.5.
Predictions whose centre lies in a UA-DETRAC "ignored region" are dropped before matching.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

SUM_KEYS = ("num_gt", "num_pred", "TP", "FP", "FN", "IDSW", "iou_sum", "IDTP", "IDFP", "IDFN",
            "MT", "ML", "n_gt_ids", "n_pred_ids", "frames")  # fmt: skip


def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def drop_ignored(pred: np.ndarray, ignore) -> np.ndarray:
    if len(pred) == 0 or not ignore:
        return pred
    cx, cy = pred[:, 2] + pred[:, 4] / 2, pred[:, 3] + pred[:, 5] / 2
    inside = np.zeros(len(pred), bool)
    for x, y, w, h in ignore:
        inside |= (cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h)
    return pred[~inside]


def _rows(a) -> np.ndarray:
    a = np.asarray(a, float)
    return np.zeros((0, 6)) if a.size == 0 else a.reshape(-1, a.shape[-1])


def _by_frame(a: np.ndarray) -> dict[int, np.ndarray]:
    out = defaultdict(lambda: np.zeros((0, a.shape[1])))
    if len(a):
        for f in np.unique(a[:, 0]):
            out[int(f)] = a[a[:, 0] == f]
    return out


def evaluate_sequence(gt: np.ndarray, pred: np.ndarray, ignore=None, thr=0.5) -> dict:
    gt, pred = _rows(gt), drop_ignored(_rows(pred), ignore)
    G, P = _by_frame(gt), _by_frame(pred)
    frames = sorted(set(G) | set(P))
    prev, last = {}, {}
    tp = fp = fn = idsw = 0
    iou_sum = 0.0
    co = defaultdict(int)  # (gt_id, pred_id) -> frames with IoU >= thr (for IDF1)
    gt_len, gt_hit = defaultdict(int), defaultdict(int)
    for f in frames:
        g, p = G[f], P[f]
        gi, pi = g[:, 1].astype(int), p[:, 1].astype(int)
        for x in gi:
            gt_len[x] += 1
        iou = iou_xywh(g[:, 2:6], p[:, 2:6]) if len(g) and len(p) else np.zeros((len(g), len(p)))
        for r, c in zip(*np.nonzero(iou >= thr), strict=True):
            co[(gi[r], pi[c])] += 1
        pidx = {pid: j for j, pid in enumerate(pi)}
        matches, used_g, used_p = [], set(), set()
        for r, gid in enumerate(gi):  # 1) keep last frame's correspondences if still valid
            j = pidx.get(prev.get(gid, -(10**9)))
            if j is not None and j not in used_p and iou[r, j] >= thr:
                matches.append((r, j))
                used_g.add(r)
                used_p.add(j)
        rg = [r for r in range(len(gi)) if r not in used_g]
        rp = [j for j in range(len(pi)) if j not in used_p]
        if rg and rp:  # 2) Hungarian on the rest
            sub = iou[np.ix_(rg, rp)]
            cost = np.where(sub >= thr, 1 - sub, 1e6)
            for r, c in zip(*linear_sum_assignment(cost), strict=True):
                if sub[r, c] >= thr:
                    matches.append((rg[r], rp[c]))
        prev = {}
        for r, j in matches:
            gid, pid = gi[r], pi[j]
            if gid in last and last[gid] != pid:
                idsw += 1
            last[gid] = prev[gid] = pid
            gt_hit[gid] += 1
            iou_sum += iou[r, j]
        tp += len(matches)
        fn += len(gi) - len(matches)
        fp += len(pi) - len(matches)

    # IDF1: one-to-one gt-id <-> pred-id assignment maximising frames matched
    gids = sorted({int(x) for x in gt[:, 1]}) if len(gt) else []
    pids = sorted({int(x) for x in pred[:, 1]}) if len(pred) else []
    idtp = 0
    if gids and pids and co:
        gpos, ppos = {g: i for i, g in enumerate(gids)}, {p: i for i, p in enumerate(pids)}
        m = np.zeros((len(gids), len(pids)))
        for (g, p), n in co.items():
            m[gpos[g], ppos[p]] = n
        r, c = linear_sum_assignment(-m)
        idtp = int(m[r, c].sum())
    ratios = [gt_hit[g] / gt_len[g] for g in gt_len]
    res = {
        "num_gt": len(gt), "num_pred": len(pred), "TP": tp, "FP": fp, "FN": fn, "IDSW": idsw,
        "iou_sum": iou_sum, "IDTP": idtp, "IDFP": len(pred) - idtp, "IDFN": len(gt) - idtp,
        "MT": int(sum(x >= 0.8 for x in ratios)), "ML": int(sum(x <= 0.2 for x in ratios)),
        "n_gt_ids": len(gids), "n_pred_ids": len(pids), "frames": len(frames),
    }  # fmt: skip
    return finish(res)


def finish(r: dict) -> dict:
    """Add the ratio metrics to summed counts."""
    r = dict(r)
    ng = max(r["num_gt"], 1)
    r["MOTA"] = 1 - (r["FN"] + r["FP"] + r["IDSW"]) / ng
    r["MOTP"] = r["iou_sum"] / r["TP"] if r["TP"] else 0.0
    r["IDP"] = r["IDTP"] / max(r["IDTP"] + r["IDFP"], 1)
    r["IDR"] = r["IDTP"] / max(r["IDTP"] + r["IDFN"], 1)
    r["IDF1"] = 2 * r["IDTP"] / max(2 * r["IDTP"] + r["IDFP"] + r["IDFN"], 1)
    r["Recall"] = r["TP"] / ng
    r["Precision"] = r["TP"] / max(r["TP"] + r["FP"], 1)
    return r


def combine(results: list[dict]) -> dict:
    """Micro-average over sequences: sum the counts, recompute the ratios."""
    return finish({k: sum(r[k] for r in results) for k in SUM_KEYS})
