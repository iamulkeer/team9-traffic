import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")


def test_encode_features_marks_missing_and_standardises():
    from ts.data import encode_features

    scaler = {"mean": [50.0, 0.5, 0.2], "std": [10.0, 0.25, 0.0]}  # std 0 must not divide by zero
    X = np.zeros((2, 3, 3), np.float32)
    X[0, 0] = [60.0, 0.5, 0.2]
    X[0, 1] = [0.0, 0.75, 0.2]  # missing speed
    out = encode_features(X, scaler)
    assert out.shape == (2, 3, 4)  # F + 1 channels
    assert out[0, 0, 0] == pytest.approx(1.0) and out[0, 0, 1] == 0.0
    assert out[0, 1, 0] == 0.0 and out[0, 1, 1] == 1.0  # missing -> speed 0, flag 1
    assert np.isfinite(out).all()


@pytest.mark.parametrize("kind", ["lstm", "gru", "transformer", "patchtst"])
def test_forecaster_shapes(kind):
    from ts.models import Forecaster

    net = Forecaster(kind, n_feat=4, n_sensors=5, d=16, layers=1, heads=2)
    x = torch.randn(3, 12, 5, 4)
    speed, logit = net(x)
    assert speed.shape == (3, 12, 5) and logit.shape == (3, 12, 5)
    with pytest.raises(ValueError):
        net(torch.randn(3, 12, 6, 4))


def test_sensor_rows_are_not_mixed():
    """Output for sensor n must depend only on sensor n's history (plus its embedding)."""
    from ts.models import Forecaster

    torch.manual_seed(0)
    net = Forecaster("gru", n_feat=4, n_sensors=3, d=8, layers=1, dropout=0.0).eval()
    x = torch.randn(2, 12, 3, 4)
    s1, _ = net(x)
    x2 = x.clone()
    x2[:, :, 0] += 10.0  # change sensor 0 only
    s2, _ = net(x2)
    assert torch.allclose(s1[:, :, 1:], s2[:, :, 1:], atol=1e-6)
    assert not torch.allclose(s1[:, :, 0], s2[:, :, 0])


def test_train_writes_contract_forecast_and_predict_roundtrip(mock_env, tmp_path, monkeypatch):
    from eval.forecast_io import read_forecast
    from ts import predict
    from ts.train import main

    ckpt_root = tmp_path / "ckpts"
    out = tmp_path / "out"
    monkeypatch.setenv("TS_CKPT_ROOT", str(ckpt_root))
    for model in ("lstm", "patchtst"):
        main(
            [
                "--dataset", "mock-la", "--model", model, "--epochs", "2", "--max-batches", "5",
                "--batch", "16", "--d", "16", "--layers", "1", "--heads", "2",
                "--ckpt-dir", str(ckpt_root / "mock-la" / model), "--out", str(out),
            ]
        )  # fmt: skip

    fc = read_forecast(out / "forecast.parquet")
    # both models kept in one file, contract columns, 15/30/45/60 present
    assert set(fc["model"]) == {"lstm", "patchtst"}
    assert set(fc["split"]) == {"val", "test"}
    assert set(fc["horizon_min"].unique()) == {15, 30, 45, 60}
    assert fc["y_pred"].notna().all()
    assert fc["p_congested"].between(0, 1).all()

    # re-running one model replaces only its rows
    main(
        [
            "--dataset", "mock-la", "--model", "lstm", "--epochs", "1", "--max-batches", "2",
            "--batch", "16", "--d", "16", "--layers", "1", "--heads", "2",
            "--ckpt-dir", str(ckpt_root / "mock-la" / "lstm"), "--out", str(out), "--resume",
        ]
    )  # fmt: skip
    fc2 = read_forecast(out / "forecast.parquet")
    assert set(fc2["model"]) == {"lstm", "patchtst"}
    assert len(fc2) == len(fc)

    from data_etl.dataset import load

    ds = load("mock-la", mmap=False)
    t = int(ds.origins("test")[3])
    res = predict(np.asarray(ds.X[t - 12 : t]), "mock-la", "lstm")
    assert res["y_pred"].shape == (12, ds.N) and res["p_congested"].shape == (12, ds.N)
    assert ((res["p_congested"] >= 0) & (res["p_congested"] <= 1)).all()


def test_report_builds_team_csv(mock_env, tmp_path):
    from ts.report import build

    fc_path = tmp_path / "forecast.parquet"
    from ts.train import main

    main(
        [
            "--dataset", "mock-la", "--model", "gru", "--epochs", "1", "--max-batches", "3",
            "--batch", "16", "--d", "16", "--layers", "1",
            "--ckpt-dir", str(tmp_path / "ck"), "--out", str(tmp_path),
        ]
    )  # fmt: skip
    res, table = build("mock-la", fc_path, tmp_path / "forecast.parquet", tmp_path / "rep")
    csv = pd.read_csv(tmp_path / "rep" / "comparison.csv")
    assert list(csv.columns) == ["source", "model", "dataset", "horizon_min", "mae", "rmse", "mape"]
    assert set(csv["horizon_min"]) == {15, 30, 45, 60}
    assert (csv["source"] == "ts").all()


# ---------------------------------------------------------------- leakage / alignment checks
def _mock_ds():
    from data_etl.dataset import load

    return load("mock-la", mmap=False)


def test_scaler_is_train_only_and_ignores_missing(mock_env):
    ds = _mock_ds()
    tr_end = ds.splits["train"][1]
    v = np.asarray(ds.X[:tr_end, :, 0], np.float64)
    v = v[v > 0]
    assert ds.scaler["mean"][0] == pytest.approx(v.mean(), rel=1e-5)
    assert ds.scaler["std"][0] == pytest.approx(v.std(), rel=1e-4)


def test_origins_keep_whole_target_window_inside_split(mock_env):
    ds = _mock_ds()
    for name in ("train", "val", "test"):
        a, b = ds.splits[name]
        t = ds.origins(name)
        assert len(t) > 0
        assert t.min() >= max(a, 12)
        assert t.max() + 12 <= b  # targets never leave the split


def test_batch_is_aligned_and_uses_past_only(mock_env):
    from ts.data import Prepared, encode_features

    ds = _mock_ds()
    prep = Prepared("mock-la", "cpu")
    origins = ds.origins("test")[[0, -1]]
    x, y, lab = prep.batch(origins)
    feat = encode_features(np.asarray(ds.X, np.float32), ds.scaler)
    for i, t in enumerate(origins):
        assert np.allclose(x[i].numpy(), feat[t - 12 : t])  # inputs end at t-1
        assert np.allclose(y[i].numpy(), ds.X[t : t + 12, :, 0])  # targets start at t
        assert np.array_equal(lab[i].numpy(), ds.labels[t : t + 12])


def test_normalisation_round_trip_and_missing_flag(mock_env):
    from ts.data import encode_features

    ds = _mock_ds()
    X = np.asarray(ds.X, np.float32)
    feat = encode_features(X, ds.scaler)
    m0, s0 = float(ds.scaler["mean"][0]), float(ds.scaler["std"][0])
    obs = X[..., 0] > 0
    assert np.allclose(feat[..., 0][obs] * s0 + m0, X[..., 0][obs], atol=1e-3)
    assert np.all(feat[..., 0][~obs] == 0) and np.all(feat[..., 1][~obs] == 1)
    assert np.all(feat[..., 1][obs] == 0)


@pytest.fixture(scope="module")
def ts_forecast(mock_env, tmp_path_factory):
    from ts.train import main

    out = tmp_path_factory.mktemp("ts_fc")
    main(
        [
            "--dataset", "mock-la", "--model", "lstm", "--epochs", "2", "--max-batches", "5",
            "--batch", "16", "--d", "16", "--layers", "1",
            "--ckpt-dir", str(out / "ck"), "--out", str(out),
        ]
    )  # fmt: skip
    return out / "forecast.parquet"


def test_forecast_file_contract(mock_env, ts_forecast):
    from eval.forecast_io import read_forecast

    ds = _mock_ds()
    fc = read_forecast(ts_forecast)
    assert set(fc["horizon_min"].unique()) == {15, 30, 45, 60}
    assert set(fc["split"].unique()) == {"val", "test"}
    assert (
        (fc["target_time"] - fc["issue_time"]) == pd.to_timedelta(fc["horizon_min"], unit="min")
    ).all()
    assert not fc.duplicated(["model", "split", "issue_time", "horizon_min", "sensor_id"]).any()
    assert set(fc["sensor_id"].astype(str)) == set(ds.sensor_ids)
    assert np.isfinite(fc["y_pred"]).all()
    assert fc["p_congested"].between(0, 1).all()
    # 1 model x (val + test) x origins x 4 horizons x sensors
    n_test = len(ds.origins("test")) * 4 * ds.N
    assert (fc["split"] == "test").sum() == n_test


def test_15min_forecast_matches_hand_computed_mae(mock_env, ts_forecast):
    """Independent check of horizon alignment: 15 min = step 3 = X[t+2]."""
    from eval.forecast_io import read_forecast
    from eval.forecast_metrics import evaluate_forecast

    ds = _mock_ds()
    fc = read_forecast(ts_forecast)
    te = ds.origins("test")
    issue_to_row = {ts: k for k, ts in enumerate(ds.issue_times(te))}
    sensor_to_col = {s: j for j, s in enumerate(ds.sensor_ids)}
    rows = fc[(fc["split"] == "test") & (fc["horizon_min"] == 15)]
    k = rows["issue_time"].map(issue_to_row).to_numpy()
    j = rows["sensor_id"].astype(str).map(sensor_to_col).to_numpy()
    truth = np.asarray(ds.X[:, :, 0])[te + 2][k, j]
    pred = rows["y_pred"].to_numpy()
    obs = truth > 0  # masked MAE: missing truth excluded
    hand = np.abs(pred[obs] - truth[obs]).mean()
    shared = evaluate_forecast(fc, "mock-la", "test")
    got = shared[(shared["model"] == "lstm") & (shared["horizon_min"] == 15)]["MAE"].item()
    assert hand == pytest.approx(got, rel=1e-4)


def test_export_matches_shared_metrics(mock_env, ts_forecast, tmp_path):
    from eval.forecast_metrics import evaluate_forecast
    from ts.export import export

    dst = tmp_path / "ts_forecast.parquet"
    export("mock-la", ts_forecast, dst)
    d = pd.read_parquet(dst)
    assert (d["y_true"] > 0).all() and set(d["congested_true"].unique()) <= {0, 1}
    got = (d["y_true"] - d["y_pred"]).abs().groupby(d["horizon_min"]).mean()
    ref = evaluate_forecast(str(ts_forecast), "mock-la").set_index("horizon_min")["MAE"]
    assert np.allclose(got.to_numpy(), ref.loc[got.index].to_numpy(), rtol=1e-4)


def test_plots_run_end_to_end(mock_env, ts_forecast):
    pytest.importorskip("matplotlib")
    from ts.plots import main
    from ts.report import build

    root = ts_forecast.parent
    build("mock-la", root / "none", ts_forecast, root)
    main(["--dataset", "mock-la", "--baselines", str(root / "none"), "--out", str(root)])
    assert (root / "figures" / "03_metrics_by_horizon.png").exists()
    assert (root / "analysis.csv").exists()
