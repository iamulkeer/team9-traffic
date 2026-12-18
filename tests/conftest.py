import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def mock_env(tmp_path_factory):
    """Small mock dataset (12 sensors, 14 days) in an isolated TEAM9_DATA."""
    root = tmp_path_factory.mktemp("team9")
    os.environ["TEAM9_DATA"] = str(root)
    os.environ["TS_CKPT_ROOT"] = str(root / "checkpoints")  # never pick up real checkpoints
    from data_etl.mocks import build_all

    build_all(root / "mock", n_sensors=12, days=14)
    return root
