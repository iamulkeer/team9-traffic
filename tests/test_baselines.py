import numpy as np

from baselines.models import SARIMA, HistoricalAverage, LightGBMLags, Persistence
from data_etl.dataset import load
from eval.forecast_metrics import horizon_metrics


def test_baselines_shapes_and_order(mock_env):
    ds = load("mock-la", mmap=False)
    t = ds.origins("test")
    y_true = np.asarray(ds.X[..., 0])[t[:, None] + np.array([2, 5, 8, 11])[None, :]]
    res = {}
    for M in (Persistence, HistoricalAverage, SARIMA, LightGBMLags):
        m = M(n_jobs=1) if M is SARIMA else M()
        y = m.fit(ds).predict(t, (3, 6, 9, 12))
        assert y.shape == (len(t), 4, ds.N) and np.isfinite(y).all()
        res[m.name] = horizon_metrics(y_true, y)["MAE"].to_numpy()
    # models that see recent history must beat HA at 15 min
    assert res["sarima"][0] < res["ha"][0]
    assert res["lightgbm"][0] < res["ha"][0]
