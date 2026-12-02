"""METR-LA / PEMS-BAY (.h5) -> team9 format.

    python -m data_etl.benchmarks --dataset metr-la  --h5 data/raw/metr-la.h5
    python -m data_etl.benchmarks --dataset pems-bay --h5 data/raw/pems-bay.h5

Raw files (from the DCRNN repo, https://github.com/liyaguang/DCRNN, "Data Preparation"):
    data/raw/metr-la.h5, data/raw/pems-bay.h5          (download the .h5 from the links there)
    data/raw/sensor_graph/*                            (already in this repo)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import data_root
from .graph import distance_matrix, graph_report
from .writer import write_dataset

SENSOR_GRAPH = Path(__file__).resolve().parents[1] / "data" / "raw" / "sensor_graph"

SPECS = {
    "metr-la": {
        "distances": "distances_la_2012.csv",
        "locations": "graph_sensor_locations.csv",
        "ids": "graph_sensor_ids.txt",
    },
    "pems-bay": {
        "distances": "distances_bay_2017.csv",
        "locations": "graph_sensor_locations_bay.csv",
        "ids": None,  # PEMS-BAY: order of columns in the .h5
    },
}


def read_h5(path: str | Path) -> pd.DataFrame:
    df = pd.read_hdf(path)  # METR-LA key 'df', PEMS-BAY key 'speed' (single object -> no key)
    df.columns = [str(c) for c in df.columns]
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()
    full = pd.date_range(df.index[0], df.index[-1], freq="5min")
    if len(full) != len(df):
        df = df.reindex(full)  # gaps -> NaN -> written as 0 (= missing)
    return df


def read_locations(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None)
    if not str(raw.iloc[0, 0]).replace(".", "").lstrip("-").isdigit():  # has header row
        raw = pd.read_csv(path)
        raw = raw[["sensor_id", "latitude", "longitude"]]
    else:
        raw = raw.iloc[:, -3:]
    raw.columns = ["sensor_id", "lat", "lon"]
    raw["sensor_id"] = raw["sensor_id"].astype(str)
    return raw.set_index("sensor_id")


def run(
    dataset: str,
    h5: str | Path,
    out: str | Path | None = None,
    graph_dir: Path = SENSOR_GRAPH,
    name: str | None = None,
):
    spec = SPECS[dataset]
    df = read_h5(h5)
    if spec["ids"]:
        ids = (graph_dir / spec["ids"]).read_text().strip().split(",")
        missing = set(ids) - set(df.columns)
        if missing:  # allowed for mocks / sensor subsets
            print(f"warning: {len(missing)} graph sensors not in h5 -> using the subset")
            ids = [i for i in ids if i in df.columns]
        df = df[ids]
    ids = list(df.columns)

    loc = read_locations(graph_dir / spec["locations"]).reindex(ids)
    dist_df = pd.read_csv(graph_dir / spec["distances"], dtype={"from": str, "to": str})
    dist = distance_matrix(dist_df, ids)

    out = Path(out) if out else data_root() / dataset
    path = write_dataset(
        out,
        name=name or dataset,
        features={"speed": df},
        dist=dist,
        lat=loc["lat"].to_numpy(),
        lon=loc["lon"].to_numpy(),
        speed_unit="mph",
        extra_meta={
            "source": str(h5),
            "missing_rate": float((df.fillna(0).to_numpy() == 0).mean()),
        },
    )
    adj = np.load(path / "graph.npz")["adj"]
    print(f"[{dataset}] T={len(df)} N={len(ids)} -> {path}")
    print("graph:", graph_report(adj))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(SPECS), required=True)
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.dataset, a.h5, a.out)


if __name__ == "__main__":
    main()
