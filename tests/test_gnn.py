"""Part 4 (GNN) on the mock dataset: windows match the contract, models train / resume / serve,
exported forecast.parquet passes the shared evaluation. CPU only, about 1 minute."""

import importlib

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")  # CI installs no torch (see .github/workflows/ci.yml)

TINY = {
    "gwnet": {"residual_channels": 8, "dilation_channels": 8, "skip_channels": 16,
              "end_channels": 16, "blocks": 4, "layers": 2, "adaptive_dim": 4, "dropout": 0.0},
    "stgcn": {"ks": 2, "kt": 3, "blocks": [[8, 4, 8], [8, 4, 8]], "end_channels": 16, "dropout": 0.0},
}  # fmt: skip


@pytest.fixture()
def gnn_env(mock_env, tmp_path, monkeypatch):
    monkeypatch.setenv("GNN_CKPT_ROOT", str(tmp_path / "ckpt"))
    monkeypatch.setenv("TEAM9_OUTPUTS", str(tmp_path / "outputs"))
    gnn = importlib.import_module("gnn")
    gnn._CACHE.clear()
    yield tmp_path
    gnn._CACHE.clear()


def _config(tmp_path, model, epochs=1):
    cfg = {
        "dataset": "mock-la",
        "features": ["speed", "tod"],
        "model": model,
        "model_args": TINY[model],
        "train": {"batch_size": 32, "lr": 0.003, "max_epochs": epochs, "patience": 5, "clip": 5,
                  "seed": 0},
    }  # fmt: skip
    p = tmp_path / f"{model}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_windows_match_contract(mock_env):
    from data_etl.dataset import load
    from gnn.data import WindowBatcher, scaler_from_dataset

    ds = load("mock-la")
    sc = scaler_from_dataset(ds)
    b = WindowBatcher(ds, ["speed", "tod"], sc)
    x_ref, y_ref, origins = ds.windows("val")
    x, y = b.get(origins[:5])
    assert x.shape == (5, 12, ds.X.shape[1], 2) and y.shape == (5, 12, ds.X.shape[1])
    np.testing.assert_allclose(y.numpy(), y_ref[:5])
    mean, std = sc["speed"]
    np.testing.assert_allclose(x[..., 0].numpy() * std + mean, x_ref[:5, ..., 0], atol=1e-3)
    tod = ds.meta["feature_names"].index("tod")
    np.testing.assert_allclose(x[..., 1].numpy(), x_ref[:5, ..., tod])


@pytest.mark.parametrize("model", ["gwnet", "stgcn"])
def test_model_shapes_and_grad(mock_env, model):
    from data_etl.dataset import load
    from gnn.train import build_model

    ds = load("mock-la")
    net = build_model({"model": model, "model_args": TINY[model]}, ds.adj)
    x = torch.randn(3, 12, ds.X.shape[1], 2)
    out = net(x)
    assert out.shape == (3, 12, ds.X.shape[1])
    out.mean().backward()
    # Graph WaveNet's last graph conv feeds no output (as in the reference code): allow a few
    params = [p for p in net.parameters() if p.requires_grad]
    assert sum(p.grad is not None for p in params) >= 0.9 * len(params)


def test_train_resume_export_predict(gnn_env, capsys):
    from data_etl.dataset import load
    from eval import evaluate_forecast
    from gnn import congestion, export, predict, train
    from gnn.data import forecast_path, run_dir

    for model in ("gwnet", "stgcn"):
        train.main(["--config", str(_config(gnn_env, model, epochs=2)), "--device", "cpu"])
        rdir = run_dir("mock-la", model)
        for f in ("best.pt", "last.pt", "run.json", "log.csv", "metrics.csv", "pred_test.npz"):
            assert (rdir / f).exists(), f
        # resuming a finished run is a no-op (Slurm template contract)
        train.main(["--config", str(_config(gnn_env, model)), "--device", "cpu", "--resume"])
        assert "already finished" in capsys.readouterr().out
        congestion.run("mock-la", model)
        assert (rdir / "calibration.npz").exists()

    metrics = export.main("mock-la", ["gwnet", "stgcn"])
    assert set(metrics["horizon_min"]) == {15, 30, 45, 60}
    assert metrics["MAE"].notna().all() and (metrics["p_source"] == "model").all()
    res = evaluate_forecast(forecast_path("mock-la", "gwnet"), "mock-la")
    assert res["MAE"].notna().all()

    ds = load("mock-la")
    o = ds.origins("test")[0]
    r = predict(np.asarray(ds.X[o - 12 : o]), ds.adj, "mock-la", "gwnet")
    assert r["y_pred"].shape == (12, ds.X.shape[1]) == r["p_congested"].shape
    assert np.all((r["p_congested"] >= 0) & (r["p_congested"] <= 1))
    # a NaN gap in the input (e.g. merged camera data) is treated as missing, not propagated
    x = np.asarray(ds.X[o - 12 : o]).copy()
    x[-3:, 0, 0] = np.nan
    r2 = predict(x, ds.adj, "mock-la", "gwnet")
    assert np.isfinite(r2["y_pred"]).all() and np.isfinite(r2["p_congested"]).all()


def test_stack_probability(gnn_env, monkeypatch, capsys):
    """gnn.stack: fit on val, same features in batch export and live predict, the default
    p_congested once fitted, calibrated fallback before / on request."""
    from data_etl.dataset import load
    from eval.forecast_io import read_forecast
    from gnn import congestion, export, predict, train
    from gnn.data import forecast_path, run_dir
    from gnn.stack import Context, Stack, load_test_prob, test_probabilities, windows

    monkeypatch.delenv("GNN_PROBA", raising=False)
    train.main(["--config", str(_config(gnn_env, "gwnet", epochs=1)), "--device", "cpu"])
    congestion.run("mock-la", "gwnet")
    ds, rdir = load("mock-la"), run_dir("mock-la", "gwnet")
    cal = congestion.Calibrator.load(rdir / "calibration.npz")
    x = np.asarray(ds.X[ds.origins("test")[0] - 12 : ds.origins("test")[0]])

    # before the stack is fitted: default falls back to calibrated, an explicit request fails
    assert load_test_prob(ds, rdir)[0] == "calibrated"
    with pytest.raises(FileNotFoundError):
        load_test_prob(ds, rdir, "stack")
    before = predict(x, ds.adj, "mock-la", "gwnet")
    assert np.allclose(before["p_congested"], cal.predict_proba(before["y_pred"][None])[0])

    zv = np.load(rdir / "pred_val.npz")
    Stack().fit(ds, cal, zv["pred"].astype(np.float32), zv["origins"]).save(rdir)
    st = Stack.load(rdir)
    p_test = test_probabilities(ds, rdir, st)
    assert p_test.shape[1] == 4 and np.all((p_test >= 0) & (p_test <= 1))

    o = ds.origins("test")[:3]
    pred = np.load(rdir / "pred_test.npz")["pred"][:3].astype(np.float32)
    batch = st.predict_proba(Context(ds, cal.sigma, st.table), None, windows(ds, o), pred)
    importlib.import_module("gnn")._CACHE.clear()  # the cached run had no stack yet
    default = predict(x, ds.adj, "mock-la", "gwnet")
    calibrated = predict(x, ds.adj, "mock-la", "gwnet", proba="calibrated")["p_congested"]
    assert default["p_congested"].shape == (12, ds.X.shape[1])
    # default is now the stack; float16 stored forecast vs float32 live: equal up to rounding
    assert np.abs(default["p_congested"] - batch[0]).max() < 0.05
    assert np.allclose(calibrated, cal.predict_proba(default["y_pred"][None])[0])

    # export uses the stack by default, the calibrated one on request
    export.main("mock-la", ["gwnet"])
    fc = read_forecast(forecast_path("mock-la", "gwnet"))
    s15 = fc[fc["horizon_min"] == 15].sort_values(["issue_time", "sensor_id"])
    assert "p_congested = stack" in capsys.readouterr().out
    assert np.allclose(s15["p_congested"].to_numpy()[: ds.X.shape[1]],
                       p_test[0, 0][np.argsort(np.asarray(ds.sensor_ids).astype(str))], atol=1e-3)  # fmt: skip
    m = export.main("mock-la", ["gwnet"], proba="calibrated")
    assert set(m["horizon_min"]) == {15, 30, 45, 60} and m["MAE"].notna().all()


def test_predict_without_checkpoint_falls_back(gnn_env):
    from gnn import predict

    with pytest.raises(NotImplementedError):
        predict(np.zeros((12, 12, 3), np.float32), None, "mock-la", "gwnet")
