import shutil

import numpy as np
import pytest

pytest.importorskip("sumolib")


@pytest.mark.skipif(
    shutil.which("sumo") is None and pytest.importorskip("sumo") is None, reason="no SUMO"
)
def test_one_day_grid_to_dataset(mock_env, tmp_path):
    from baku_sim.convert import convert
    from baku_sim.generate import generate
    from data_etl.dataset import load

    raw = generate(tmp_path / "raw", grid=True, days=1, peak_vph=1500, jobs=1)
    path = convert(raw, tmp_path / "proc", name="baku-test")
    ds = load(path)
    assert ds.X.shape == (288, len(ds.sensor_ids), 5)
    assert ds.feature_names == ["speed", "flow", "occupancy", "tod", "dow"]
    assert (np.asarray(ds.X[..., 0]) > 0).all()  # no missing speed in simulation
    assert (path / "geometry.json").exists()
