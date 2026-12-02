import json
import shutil

import yaml

from pipeline.run_demo import run


def test_demo_runs_end_to_end(mock_env, tmp_path):
    m = mock_env / "mock"
    cfg = {
        "dataset": "does-not-exist",
        "fallback_dataset": "mock-la",
        "out": str(tmp_path / "demo"),
        "cameras": [{"config": str(m / "camera_config.yaml"), "video": "nope.mp4",
                     "mock_obs": str(m / "cv_obs.parquet"), "mock_video": str(m / "annotated.mp4")}],
        "forecast_files": {},
        "baseline_models": ["ha"],
        "rl_eval": "nope.csv",
        "mock_rl_eval": str(m / "rl_eval.csv"),
    }  # fmt: skip
    p = tmp_path / "demo.yaml"
    p.write_text(yaml.safe_dump(cfg))
    out = run(str(p))
    man = json.loads((out / "manifest.json").read_text())
    assert man["dataset"] == "mock-la" and man["rl"]["source"] == "mock"
    for f in (
        "forecast.parquet",
        "live_forecast.parquet",
        "metrics.csv",
        "rl_summary.csv",
        "x_hist.npy",
    ):
        assert (out / f).exists(), f
    shutil.rmtree(out)
