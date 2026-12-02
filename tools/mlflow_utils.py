"""Tiny helper so every part logs runs to the same MLflow file store.

from tools.mlflow_utils import start_run
with start_run("part3-lstm", params={"hidden": 128}) as run:
    mlflow.log_metrics(metrics)
"""

from __future__ import annotations

import os
from contextlib import contextmanager

DEFAULT_URI = "file:/data/teams/team9/mlruns"


@contextmanager
def start_run(experiment: str, run_name: str | None = None, params: dict | None = None):
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        if params:
            mlflow.log_params(params)
        yield run
