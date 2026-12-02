"""team9 Streamlit dashboard.

    streamlit run dashboard/app.py -- --run outputs/demo
(or simply: python -m pipeline.run_demo --serve)

Tabs: road map (forecast congestion, horizon slider) | camera | RL vs fixed-time | metrics
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_etl.dataset import load  # noqa: E402

# status palette (congestion state) + categorical order (controllers / models)
STATUS = [  # label, upper bound of p_congested, rgb
    ("free", 0.25, (10, 172, 35)),
    ("slow", 0.5, (251, 179, 21)),
    ("heavy", 0.75, (241, 138, 89)),
    ("jam", 1.01, (220, 60, 61)),
]
CATEGORICAL = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
CONTROLLER_ORDER = ["fixed_webster", "actuated", "max_pressure", "dqn", "ppo", "ppo_forecast"]


def run_dir() -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/demo")
    a, _ = ap.parse_known_args()
    return Path(a.run)


@st.cache_data
def load_run(run: str):
    man = json.loads((Path(run) / "manifest.json").read_text())
    fc = pd.read_parquet(man["forecast"]["file"])
    return man, fc


@st.cache_resource
def load_ds(path: str):
    return load(path, mmap=False)


def status_of(p):
    for label, hi, rgb in STATUS:
        if p < hi:
            return label, rgb
    return STATUS[-1][0], STATUS[-1][2]


def road_layer(df: pd.DataFrame, geometry: dict | None, ds):
    if geometry:
        df = df.assign(path=df["sensor_id"].map(geometry))
        return pdk.Layer(
            "PathLayer",
            df,
            get_path="path",
            get_color="color",
            get_width=7,
            width_units="'pixels'",
            pickable=True,
            rounded=True,
        )
    return pdk.Layer(
        "ScatterplotLayer",
        df,
        get_position=["lon", "lat"],
        get_fill_color="color",
        get_radius=7,
        radius_units="'pixels'",
        pickable=True,
        stroked=True,
        get_line_color=[255, 255, 255],
        line_width_min_pixels=2,
    )


def graph_layer(ds):
    i, j = np.nonzero(np.asarray(ds.adj) > 0)
    keep = i != j
    e = pd.DataFrame(
        {
            "s": np.c_[ds.lon[i[keep]], ds.lat[i[keep]]].tolist(),
            "t": np.c_[ds.lon[j[keep]], ds.lat[j[keep]]].tolist(),
        }
    )
    return pdk.Layer(
        "LineLayer",
        e,
        get_source_position="s",
        get_target_position="t",
        get_color=[160, 160, 160, 90],
        get_width=1,
    )


def tab_map(man, fc, ds):
    models = sorted(fc["model"].unique())
    c1, c2, c3 = st.columns([1, 1, 2])
    model = c1.selectbox(
        "Model", models, index=models.index("lightgbm") if "lightgbm" in models else 0
    )
    horizon = c2.select_slider("Horizon (min)", options=[15, 30, 45, 60], value=30)
    f = fc[(fc["model"] == model) & (fc["horizon_min"] == horizon)]
    times = pd.DatetimeIndex(sorted(f["issue_time"].unique()))
    days = sorted({t.date() for t in times})
    day = c3.selectbox("Day (test split)", days, index=0)
    tday = [t for t in times if t.date() == day]
    default = min(tday, key=lambda t: abs(t.hour * 60 + t.minute - 8 * 60 - 30))
    t = st.select_slider(
        "Issue time (forecast made at)",
        options=tday,
        value=default,
        format_func=lambda x: x.strftime("%H:%M"),
    )
    cur = f[f["issue_time"] == t].copy()
    unit = ds.meta["speed_unit"]
    sid = {s: i for i, s in enumerate(ds.sensor_ids)}
    idx = cur["sensor_id"].map(sid).to_numpy()
    tgt = ds.timestamps.get_indexer(pd.DatetimeIndex(cur["target_time"]))
    cur["actual"] = np.where(tgt >= 0, np.asarray(ds.X)[tgt.clip(0), idx, 0], np.nan)
    cur["lat"], cur["lon"] = ds.lat[idx], ds.lon[idx]
    st_rgb = cur["p_congested"].fillna(0).map(status_of)
    cur["state"] = [s[0] for s in st_rgb]
    cur["color"] = [list(s[1]) for s in st_rgb]
    cur["tip"] = cur.apply(
        lambda r: f"{r.sensor_id}: forecast {r.y_pred:.1f} {unit}, actual {r.actual:.1f}, "
        f"P(congested) {r.p_congested:.2f} [{r.state}]",
        axis=1,
    )
    geo_file = Path(ds.path) / "geometry.json"
    geometry = json.loads(geo_file.read_text()) if geo_file.exists() else None
    layers = ([] if geometry else [graph_layer(ds)]) + [road_layer(cur, geometry, ds)]
    span = max(
        float(np.nanmax(ds.lon) - np.nanmin(ds.lon)),
        float(np.nanmax(ds.lat) - np.nanmin(ds.lat)),
        1e-3,
    )
    zoom = float(np.clip(np.log2(560 * 360 / (512 * span)), 8, 17))  # fit the network in ~560 px
    view = pdk.ViewState(
        latitude=float(np.nanmean(ds.lat)), longitude=float(np.nanmean(ds.lon)), zoom=zoom
    )
    left, right = st.columns([3, 1])
    with left:
        st.caption(
            f"{ds.meta['name']} · {model} · forecast at {t:%Y-%m-%d %H:%M} for "
            f"{(t + pd.Timedelta(minutes=horizon)):%H:%M} (+{horizon} min)"
        )
        st.pydeck_chart(
            pdk.Deck(
                layers=layers, initial_view_state=view, map_style=None, tooltip={"text": "{tip}"}
            )
        )
        st.markdown(
            " ".join(
                f"<span style='display:inline-block;width:12px;height:12px;border-radius:3px;"
                f"background:rgb{rgb};margin:0 4px 0 12px'></span>{lab} (p<{min(hi, 1):.2f})"
                for lab, hi, rgb in STATUS
            ),
            unsafe_allow_html=True,
        )
    with right:
        st.metric(
            "Roads predicted congested", f"{int((cur['p_congested'] >= 0.5).sum())} / {len(cur)}"
        )
        lab = np.where(tgt >= 0, np.asarray(ds.labels)[tgt.clip(0), idx], -1)
        st.metric(
            "Actually congested at target time",
            f"{int((lab == 1).sum())} / {int((lab >= 0).sum())}",
        )
        st.markdown("**Top-10 risk roads**")
        top = cur.nlargest(10, "p_congested")[["sensor_id", "p_congested", "y_pred", "actual"]]
        st.dataframe(top.round(2), hide_index=True, width="stretch")

    # forecast vs actual for one road over the day
    road = st.selectbox(
        "Road / sensor",
        list(ds.sensor_ids),
        index=int(idx[np.argmax(cur["p_congested"].to_numpy())]),
    )
    n = sid[road]
    fr = f[(f["sensor_id"] == road) & (pd.DatetimeIndex(f["target_time"]).date == day)]
    d0 = pd.Timestamp(day)
    rng = (ds.timestamps >= d0) & (ds.timestamps < d0 + pd.Timedelta(days=1))
    act = pd.DataFrame(
        {"time": ds.timestamps[rng], "speed": np.asarray(ds.X)[rng, n, 0], "series": "actual"}
    )
    prd = pd.DataFrame(
        {"time": fr["target_time"], "speed": fr["y_pred"], "series": f"{model} +{horizon} min"}
    )
    both = pd.concat([act[act["speed"] > 0], prd])
    ch = (
        alt.Chart(both)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("speed:Q", title=f"speed ({unit})"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(range=CATEGORICAL[:2]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["time:T", "series:N", alt.Tooltip("speed:Q", format=".1f")],
        )
        .properties(height=240)
    )
    rule = (
        alt.Chart(pd.DataFrame({"t": [t]}))
        .mark_rule(color="#666666", strokeDash=[4, 3])
        .encode(x="t:T")
    )
    st.altair_chart(ch + rule, width="stretch")


def tab_camera(man):
    cams = man.get("cameras", [])
    if not cams:
        st.info("No cameras configured.")
        return
    cam = (
        cams[0]
        if len(cams) == 1
        else next(
            c
            for c in cams
            if c["camera_id"] == st.selectbox("Camera", [c["camera_id"] for c in cams])
        )
    )
    st.caption(f"camera {cam['camera_id']} → road {cam['edge_id']} · source: {cam['source']}")
    c1, c2 = st.columns([3, 2])
    with c1:
        if cam.get("video") and Path(cam["video"]).exists():
            st.video(cam["video"])
        else:
            st.info("No annotated video yet (Part 2).")
    obs = pd.read_parquet(cam["cv_obs"])
    allw = obs[obs["lane_id"] == "all"]
    with c2:
        last = allw.iloc[-1]
        a, b, c = st.columns(3)
        a.metric("Vehicles / min", int(last["count_total"]))
        b.metric("Density, veh/km", f"{last['density_veh_km']:.0f}")
        c.metric("Speed, km/h", f"{last['speed_kmh']:.0f}")
        cls = allw.melt(
            "window_start",
            [c for c in allw.columns if c.startswith("count_") and c != "count_total"],
            var_name="class",
            value_name="count",
        )
        cls["class"] = cls["class"].str.replace("count_", "")
        st.altair_chart(
            alt.Chart(cls)
            .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
            .encode(
                x=alt.X("window_start:T", title=None),
                y=alt.Y("sum(count):Q", title="vehicles / min"),
                color=alt.Color(
                    "class:N",
                    scale=alt.Scale(domain=["car", "bus", "van", "others"], range=CATEGORICAL[:4]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=["window_start:T", "class:N", "sum(count):Q"],
            )
            .properties(height=200),
            width="stretch",
        )
    for col, title in (("speed_kmh", "speed (km/h)"), ("density_veh_km", "density (veh/km)")):
        st.altair_chart(
            alt.Chart(allw)
            .mark_line(strokeWidth=2, color=CATEGORICAL[0])
            .encode(
                x=alt.X("window_start:T", title=None),
                y=alt.Y(f"{col}:Q", title=title),
                tooltip=["window_start:T", alt.Tooltip(f"{col}:Q", format=".1f")],
            )
            .properties(height=150),
            width="stretch",
        )


def tab_rl(man):
    df = pd.read_csv(man["rl"]["file"])
    st.caption(
        f"source: {man['rl']['source']} · {df['seed'].nunique()} seeds × {df['scenario'].nunique()} scenarios"
    )
    summ = pd.read_csv(man["metrics"]["rl"])
    order = [c for c in CONTROLLER_ORDER if c in set(df["controller"])] + sorted(
        set(df["controller"]) - set(CONTROLLER_ORDER)
    )
    cols = st.columns(len(summ["scenario"].unique()))
    for col, (sc, g) in zip(cols, summ.groupby("scenario", sort=False), strict=False):
        best = g[g["controller"] != "fixed_webster"].nsmallest(1, "mean").iloc[0]
        col.metric(
            f"{sc}: best vs fixed-time",
            best["controller"],
            f"{best['vs_fixed_pct']:.1f}% less waiting",
        )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "controller:N", sort=order, title=None, axis=alt.Axis(labels=False, ticks=False)
            ),
            y=alt.Y("mean(avg_wait_s):Q", title="avg waiting time (s)"),
            color=alt.Color(
                "controller:N",
                sort=order,
                scale=alt.Scale(domain=order, range=CATEGORICAL[: len(order)]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "controller:N",
                alt.Tooltip("mean(avg_wait_s):Q", format=".1f"),
                alt.Tooltip("stdev(avg_wait_s):Q", format=".1f"),
            ],
            column=alt.Column("scenario:N", title=None),
        )
        .properties(width=210, height=260)
    )
    st.altair_chart(bars)
    st.dataframe(
        summ.rename(columns={"mean": "wait_mean_s", "std": "wait_std_s"}),
        hide_index=True,
        width="stretch",
    )


def tab_metrics(man):
    m = pd.read_csv(man["metrics"]["forecast"])
    st.caption(
        "Computed with eval/forecast_metrics.py (masked MAE/RMSE/MAPE, congestion F1/AUROC), test split"
    )
    line = (
        alt.Chart(m)
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True))
        .encode(
            x=alt.X("horizon_min:O", title="horizon (min)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("MAE:Q", title="MAE"),
            color=alt.Color(
                "model:N",
                scale=alt.Scale(range=CATEGORICAL),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "model:N",
                "horizon_min:O",
                alt.Tooltip("MAE:Q", format=".3f"),
                alt.Tooltip("F1:Q", format=".3f"),
            ],
        )
        .properties(height=260)
    )
    st.altair_chart(line, width="stretch")
    st.dataframe(m.round(3), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="team9 · Traffic", layout="wide")
    run = run_dir()
    if not (run / "manifest.json").exists():
        st.error(
            f"No pipeline run in {run}. Run: python -m pipeline.run_demo --config configs/demo.yaml"
        )
        return
    man, fc = load_run(str(run))
    ds = load_ds(man["dataset_path"])
    st.title("AI traffic congestion forecasting & signal control")
    st.caption(
        f"dataset **{man['dataset']}** · forecast sources: {', '.join(man['forecast']['sources'])} · run {man['created']}"
    )
    t1, t2, t3, t4 = st.tabs(["Road map", "Camera", "RL vs fixed-time", "Metrics"])
    with t1:
        tab_map(man, fc, ds)
    with t2:
        tab_camera(man)
    with t3:
        tab_rl(man)
    with t4:
        tab_metrics(man)


main()
