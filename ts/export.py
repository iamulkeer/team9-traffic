"""Test forecasts with the column names Part 4 uses, so both can be compared directly.

python -m ts.export --dataset metr-la   ->  outputs/ts/<dataset>/ts_forecast.parquet

Columns: timestamp, sensor_id, horizon_min, y_true, y_pred, congestion_prob, congested_true
plus target_time, model. `timestamp` is the ISSUE time (last observed step); y_true and
congested_true belong to target_time = timestamp + horizon_min. Rows whose true speed is
missing (0) are dropped. The contract v1 file (forecast.parquet) stays the main deliverable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from eval.forecast_io import frame_to_arrays
from eval.forecast_metrics import get_targets

from .report import models_in, read_model

MIN = (15, 30, 45, 60)


def export(dataset: str, src: Path, dst: Path) -> int:
    y_true, labels, issue, ds = get_targets(dataset, "test")
    S, H, N = y_true.shape
    keep = (y_true > 0).reshape(-1)
    ts = np.repeat(issue.to_numpy(), H * N)[keep]
    hz = np.tile(np.repeat(np.array(MIN, np.int16), N), S)[keep]
    base = {
        "timestamp": ts,
        "target_time": ts + hz.astype("timedelta64[m]"),
        "sensor_id": np.tile(ds.sensor_ids, S * H)[keep],
        "horizon_min": hz,
        "y_true": y_true.reshape(-1)[keep],
        "congested_true": (labels.reshape(-1)[keep] == 1).astype(np.int8),
    }
    table = pa.Table.from_pandas(pd.DataFrame(base), preserve_index=False)
    writer, rows = None, 0
    for m in models_in(src):
        y, p = frame_to_arrays(read_model(src, m, dataset, "test"), issue, ds.sensor_ids, MIN)
        t = table.append_column("y_pred", pa.array(y.reshape(-1)[keep]))
        t = t.append_column("congestion_prob", pa.array(p.reshape(-1)[keep]))
        t = t.append_column("model", pa.array([m] * len(t)))
        writer = writer or pq.ParquetWriter(dst, t.schema, compression="zstd")
        writer.write_table(t)
        rows += len(t)
    writer.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="metr-la")
    a = ap.parse_args()
    root = Path(f"outputs/ts/{a.dataset}")
    dst = root / "ts_forecast.parquet"
    print(f"wrote {dst}: {export(a.dataset, root / 'forecast.parquet', dst):,} rows")


if __name__ == "__main__":
    main()
