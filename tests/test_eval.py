import numpy as np
import pandas as pd
import pytest

from eval.forecast_io import arrays_to_frame, frame_to_arrays
from eval.forecast_metrics import (
    congestion_metrics,
    evaluate_arrays,
    evaluate_forecast,
    get_targets,
    masked_mae,
    masked_mape,
    masked_rmse,
)


def test_masked_metrics_ignore_zeros():
    y = np.array([10.0, 0.0, 20.0])
    p = np.array([12.0, 99.0, 18.0])
    assert masked_mae(p, y) == pytest.approx(2.0)
    assert masked_rmse(p, y) == pytest.approx(2.0)
    assert masked_mape(p, y) == pytest.approx((0.2 + 0.1) / 2 * 100)


def test_congestion_metrics_perfect_and_unknown():
    lab = np.array([1, 0, -1, 1, 0])
    p = np.array([0.9, 0.1, 0.9, 0.8, 0.2])
    m = congestion_metrics(lab, p)
    assert m["F1"] == 1.0 and m["AUROC"] == 1.0 and m["PR_AUC"] == 1.0
    assert m["Brier"] == pytest.approx((0.1**2 + 0.1**2 + 0.2**2 + 0.2**2) / 4)


def test_precision_at_k_and_evaluate_arrays():
    lab = np.ones((2, 12, 4), dtype=int)
    lab[:, :, 2:] = 0  # sensors 0,1 congested; 2,3 free
    p = np.broadcast_to(np.array([0.9, 0.8, 0.2, 0.1]), (2, 12, 4)).copy()
    yt = np.full((2, 12, 4), 50.0)
    res = evaluate_arrays(yt, yt, labels=lab, p_congested=p)
    assert res["PR_AUC"].min() == pytest.approx(1.0)
    assert res["precision_at_10"].min() == pytest.approx(0.5)


def test_horizon_selection():
    rng = np.random.default_rng(0)
    yt = rng.uniform(10, 60, (5, 12, 3))
    yp = yt.copy()
    yp[:, 2] += 1.0  # only step 3 (15 min) is off by 1
    res = evaluate_arrays(yt, yp)
    assert list(res["horizon_min"]) == [15, 30, 45, 60]
    assert res["MAE"].tolist() == pytest.approx([1.0, 0, 0, 0])


def test_frame_roundtrip():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(4, 12, 3)).astype(np.float32)
    issue = pd.date_range("2026-01-01", periods=4, freq="5min")
    df = arrays_to_frame(y, issue, ["a", "b", "c"], "m", "d", horizons_steps=tuple(range(1, 13)))
    back, p = frame_to_arrays(df, issue, ["a", "b", "c"], [15, 30, 45, 60])
    np.testing.assert_allclose(back, y[:, [2, 5, 8, 11]])
    assert np.isnan(p).all()
    assert (df["target_time"] - df["issue_time"]).dt.total_seconds().max() == 3600


def test_perfect_forecast_scores_zero(mock_env):
    y_true, labels, issue, ds = get_targets("mock-la", "test", tuple(range(1, 13)))
    df = arrays_to_frame(y_true, issue, ds.sensor_ids, "oracle", "mock-la",
                         horizons_steps=tuple(range(1, 13)), p_congested=(labels == 1).astype(float))  # fmt: skip
    res = evaluate_forecast(df, "mock-la")
    assert res["MAE"].max() == pytest.approx(0.0)
    assert res["F1"].min() == pytest.approx(1.0)
