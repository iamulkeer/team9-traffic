"""One command for the whole demo:

    python -m pipeline.run_demo --config configs/demo.yaml            # run all stages
    python -m pipeline.run_demo --config configs/demo.yaml --serve    # ... and open the dashboard

Stages (each one falls back to mocks/baselines if the owning part is not ready yet,
so the demo ALWAYS runs end-to-end; the manifest says what was real and what was a fallback):

    1. cv        video -> cv.infer_video (Part 2)          -> cv_obs.parquet, annotated.mp4
    2. features  cv_obs 60 s -> 5-min sensor features; merge into the Baku-Sim history window
    3. forecast  gnn.predict (Part 4) / ts.predict (Part 3) on the live window; test-split
                 forecasts from Parts 3/4 files, else HA + LightGBM baselines
    4. rl        rl_eval.csv from Part 5 (+ p_congested exported for the RL state)
    5. metrics   eval/forecast_metrics on every forecast + RL summary
Everything lands in <out>/ with manifest.json, which the Streamlit dashboard reads.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data_etl.dataset import load, resolve
from eval.forecast_io import arrays_to_frame
from eval.forecast_metrics import evaluate_forecast, speed_to_pcong

ROOT = Path(__file__).resolve().parents[1]


def log(stage, msg):
    print(f"[{time.strftime('%H:%M:%S')}] {stage:<9} {msg}", flush=True)


def to_browser_mp4(src: Path, dst: Path) -> Path:
    """Browsers need H.264; OpenCV writes mp4v. Transcode if ffmpeg exists, else copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
             "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)],
            capture_output=True,
        )  # fmt: skip
        if r.returncode == 0:
            return dst
    shutil.copy(src, dst)
    return dst


# ------------------------------------------------------------------ 1. CV
def stage_cv(cfg, out: Path, man: dict):
    cams = []
    for cam in cfg.get("cameras", []):
        cam_cfg = yaml.safe_load(Path(cam["config"]).read_text(encoding="utf-8"))
        pre_obs = Path(cam.get("precomputed_obs") or "")
        pre_video = Path(cam.get("precomputed_video") or "")
        try:
            import cv as part2

            r = part2.infer_video(cam["video"], cam_cfg, out_dir=str(out / "cv"))
            obs, video, source = Path(r["cv_obs"]), Path(r["annotated_video"]), "part2"
        except (NotImplementedError, ImportError, FileNotFoundError) as e:
            if cam.get("precomputed_obs") and pre_obs.exists():
                # real Part 2 output computed on the GPU server (raw video / weights not on this machine)
                log("cv", f"{cam_cfg['camera_id']}: no live inference ({e.__class__.__name__}) "
                          f"-> precomputed Part 2 output {pre_obs}")  # fmt: skip
                obs, source = pre_obs, "part2-precomputed"
                has_video = cam.get("precomputed_video") and pre_video.exists()
                video = pre_video if has_video else Path(cam["mock_video"])
            else:
                log(
                    "cv",
                    f"{cam_cfg['camera_id']}: Part 2 not ready ({e.__class__.__name__}) -> mock",
                )
                obs, video, source = Path(cam["mock_obs"]), Path(cam["mock_video"]), "mock"
        if not obs.exists():
            fallback_obs = Path("data/mock/cv_obs.parquet")
            log("cv", f"{cam_cfg['camera_id']}: {obs} not found -> {fallback_obs}")
            obs = fallback_obs
        cid = cam_cfg["camera_id"]
        df = pd.read_parquet(obs)
        df.to_parquet(out / f"cv_obs_{cid}.parquet", index=False)
        vid = to_browser_mp4(video, out / f"annotated_{cid}.mp4") if video.exists() else None
        (out / f"camera_{cid}.yaml").write_text(yaml.safe_dump(cam_cfg, sort_keys=False))
        cams.append({"camera_id": cid, "edge_id": cam_cfg["edge_id"], "source": source,
                     "cv_obs": str(out / f"cv_obs_{cid}.parquet"), "video": str(vid) if vid else None})  # fmt: skip
        log("cv", f"{cid}: {len(df)} windows ({source})")
    man["cameras"] = cams


# ------------------------------------------------------------------ 2. features
def cv_to_5min(df: pd.DataFrame) -> pd.DataFrame:
    """60-s camera windows (lane_id == 'all') -> 5-min speed (km/h), flow (veh/h), occupancy."""
    d = df[df["lane_id"] == "all"].copy()
    d["bin"] = pd.to_datetime(d["window_start"]).dt.floor("5min")
    g = d.groupby("bin").agg(
        speed=("speed_kmh", "mean"),
        count=("count_total", "sum"),
        occupancy=("occupancy", "mean"),
        density=("density_veh_km", "mean"),
        n=("count_total", "size"),
    )
    g["flow"] = g["count"] * 60 / g["n"].clip(lower=1)  # veh/min -> veh/h
    return g


def stage_features(cfg, out: Path, man: dict, ds):
    """Build the live input window x_hist [12, N, F] at the demo origin.

    History comes from the dataset; sensors watched by a camera get their last steps
    overwritten by CV measurements (aligned on time of day).
    """
    test = ds.origins("test")
    origin = int(cfg.get("demo_origin") or test[len(test) // 3])
    x_hist = np.array(ds.X[origin - 12 : origin], dtype=np.float32)
    names = ds.feature_names
    sid = {s: i for i, s in enumerate(ds.sensor_ids)}
    merged = []
    for cam in man.get("cameras", []):
        if cam["edge_id"] not in sid:  # mock camera: attach it to the busiest road
            flow_ch = names.index("flow") if "flow" in names else 0
            busiest = int(np.asarray(ds.X[: ds.splits["train"][1], :, flow_ch]).mean(0).argmax())
            log(
                "features",
                f"{cam['camera_id']}: edge {cam['edge_id']} not in dataset -> {ds.sensor_ids[busiest]}",
            )
            cam["edge_id"] = str(ds.sensor_ids[busiest])
        cv5 = cv_to_5min(pd.read_parquet(cam["cv_obs"]))
        n = sid[cam["edge_id"]]
        k = min(len(cv5), 12)
        for f in ("speed", "flow", "occupancy"):
            if f in names and f in cv5:
                x_hist[-k:, n, names.index(f)] = cv5[f].to_numpy()[-k:]
        merged.append({"camera_id": cam["camera_id"], "sensor_index": n, "steps": k})
    np.save(out / "x_hist.npy", x_hist)
    man["features"] = {
        "origin": origin,
        "issue_time": str(ds.timestamps[origin - 1]),
        "cv_merged": merged,
    }
    log("features", f"x_hist {x_hist.shape}, CV merged into {len(merged)} sensor(s)")
    return origin, x_hist


# ------------------------------------------------------------------ 3. forecast
def stage_forecast(cfg, out: Path, man: dict, ds, origin, x_hist):
    name = ds.meta["name"]
    issue = ds.timestamps[[origin - 1]]
    live, used = [], []
    for part, mod_name, kwargs in (("part4", "gnn", {"adj": ds.adj}), ("part3", "ts", {})):
        try:
            mod = __import__(mod_name)
            r = mod.predict(x_hist, dataset=name, **kwargs)
            live.append(
                arrays_to_frame(r["y_pred"][None], issue, ds.sensor_ids, mod_name, name, "live",
                                tuple(range(1, 13)), p_congested=None if r.get("p_congested") is None
                                else r["p_congested"][None])  # fmt: skip
            )
            used.append(part)
        except (NotImplementedError, ImportError):
            pass

    # test-split forecasts: files from Parts 3/4 if they exist, else baselines
    frames = []
    for model, path in (cfg.get("forecast_files") or {}).items():
        p = Path(str(path).format(dataset=name))
        if not p.exists() and p.as_posix().startswith("/data/teams/team9/"):  # as_posix: Windows
            local_p = Path(p.as_posix().removeprefix("/data/teams/team9/"))
            if local_p.exists():
                p = local_p
        if p.exists():
            f = pd.read_parquet(p)
            frames.append(f[f["dataset"] == name])
            used.append(model)
            log("forecast", f"{model}: loaded {p}")
    if not frames:
        from baselines.models import MODELS

        origins = ds.origins("test")
        for m in cfg.get("baseline_models", ["ha", "lightgbm"]):
            t0 = time.time()
            model = MODELS[m]().fit(ds)
            steps = (3, 6, 9, 12)
            y = model.predict(origins, steps)
            p = model.predict_proba(origins, steps) if hasattr(model, "predict_proba") else None
            if p is None or np.isnan(p).all():
                p = speed_to_pcong(y, ds.congestion["threshold"], ds.congestion["freeflow"])
            frames.append(arrays_to_frame(y, ds.issue_times(origins), ds.sensor_ids, m, name,
                                          "test", steps, p_congested=p))  # fmt: skip
            if not live:  # live forecast from the same baseline
                yl = model.predict(np.array([origin]), steps)
                pl = (model.predict_proba(np.array([origin]), steps) if hasattr(model, "predict_proba")
                      else speed_to_pcong(yl, ds.congestion["threshold"], ds.congestion["freeflow"]))  # fmt: skip
                live.append(
                    arrays_to_frame(
                        yl, issue, ds.sensor_ids, m, name, "live", steps, p_congested=pl
                    )
                )
            log("forecast", f"baseline {m}: {time.time() - t0:.1f}s")
        used.append("baselines")
    fc = pd.concat(frames, ignore_index=True)
    fc.to_parquet(out / "forecast.parquet", index=False)
    if not live:  # reuse real test-split forecast at the demo issue time when torch isn't installed
        issue_ts = pd.Timestamp(issue[0])
        sl = fc[pd.to_datetime(fc["issue_time"]) == issue_ts].copy()
        if sl.empty:
            nearest = pd.to_datetime(fc["issue_time"]).iloc[
                (pd.to_datetime(fc["issue_time"]) - issue_ts).abs().argsort().iloc[0]
            ]
            sl = fc[pd.to_datetime(fc["issue_time"]) == nearest].copy()
        sl["split"] = "live"
        live.append(sl)
        log("forecast", f"live slice from loaded forecasts ({len(sl)} rows)")
    lv = pd.concat(live, ignore_index=True)
    lv.to_parquet(out / "live_forecast.parquet", index=False)
    man["forecast"] = {"sources": used, "models": sorted(fc["model"].unique().tolist()),
                       "file": str(out / "forecast.parquet"), "live": str(out / "live_forecast.parquet")}  # fmt: skip
    return fc, lv


# ------------------------------------------------------------------ 4. RL
def stage_rl(cfg, out: Path, man: dict, live: pd.DataFrame):
    # p_congested per road for the RL state (Part 4 -> Part 5)
    pc = live.pivot_table(index="sensor_id", columns="horizon_min", values="p_congested")
    pc.columns = [f"p_cong_{c}min" for c in pc.columns]
    pc.reset_index().to_parquet(out / "pcong_for_rl.parquet", index=False)
    src = Path(cfg.get("rl_eval", ""))
    if not src.exists() and src.as_posix().startswith("/data/teams/team9/"):  # as_posix: Windows
        local_src = Path(src.as_posix().removeprefix("/data/teams/team9/"))
        if local_src.exists():
            src = local_src
    source = "part5"
    if not src.exists():
        src, source = Path(cfg["mock_rl_eval"]), "mock"
        log("rl", "Part 5 rl_eval.csv not found -> mock")
    df = pd.read_csv(src)
    df.to_csv(out / "rl_eval.csv", index=False)
    man["rl"] = {"source": source, "file": str(out / "rl_eval.csv")}


# ------------------------------------------------------------------ 5. metrics
def rl_summary(df: pd.DataFrame, baseline="fixed_webster") -> pd.DataFrame:
    g = df.groupby(["scenario", "controller"])["avg_wait_s"].agg(["mean", "std"]).reset_index()
    base = g[g["controller"] == baseline].set_index("scenario")["mean"]
    g["vs_fixed_pct"] = (1 - g["mean"] / g["scenario"].map(base)) * 100
    return g.round(2)


def stage_metrics(cfg, out: Path, man: dict, fc, dataset):
    res = evaluate_forecast(fc, dataset, "test")
    res.to_csv(out / "metrics.csv", index=False)
    rl_summary(pd.read_csv(out / "rl_eval.csv")).to_csv(out / "rl_summary.csv", index=False)
    man["metrics"] = {"forecast": str(out / "metrics.csv"), "rl": str(out / "rl_summary.csv")}
    best = res[res["horizon_min"] == 30].sort_values("MAE").iloc[0]
    log("metrics", f"best @30min: {best['model']} MAE={best['MAE']:.3f} F1={best['F1']:.3f}")


# ------------------------------------------------------------------ main
def run(config: str):
    cfg = yaml.safe_load(Path(config).read_text())
    out = Path(cfg.get("out", "outputs/demo"))
    out.mkdir(parents=True, exist_ok=True)
    dataset = cfg["dataset"]
    if not (resolve(dataset) / "X.npy").exists():
        log("data", f"{dataset} not found -> fallback {cfg['fallback_dataset']}")
        dataset = cfg["fallback_dataset"]
        if not (resolve(dataset) / "X.npy").exists():
            log("data", "building mocks (python -m data_etl.mocks)")
            from data_etl.mocks import build_all

            build_all(Path("data/mock"))
    ds = load(dataset, mmap=False)
    man = {"dataset": ds.meta["name"], "dataset_path": str(ds.path), "created": time.ctime()}
    t0 = time.time()
    stage_cv(cfg, out, man)
    origin, x_hist = stage_features(cfg, out, man, ds)
    fc, live = stage_forecast(cfg, out, man, ds, origin, x_hist)
    stage_rl(cfg, out, man, live)
    stage_metrics(cfg, out, man, fc, dataset)
    man["runtime_s"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    log("done", f"{out}/manifest.json  ({man['runtime_s']} s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--serve", action="store_true", help="start the Streamlit dashboard after")
    a = ap.parse_args()
    out = run(a.config)
    if a.serve:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard" / "app.py"),
                        "--", "--run", str(out)])  # fmt: skip


if __name__ == "__main__":
    main()
