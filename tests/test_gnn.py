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


def test_predict_without_checkpoint_falls_back(gnn_env):
    from gnn import predict

    with pytest.raises(NotImplementedError):
        predict(np.zeros((12, 12, 3), np.float32), None, "mock-la", "gwnet")
