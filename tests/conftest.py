import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_generator():
    spec = importlib.util.spec_from_file_location("make_synthetic_data", ROOT / "scripts" / "make_synthetic_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def synthetic_files(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    train_p, test_p = _load_generator().write_split(out, cards=80, seed=3)
    return train_p, test_p


@pytest.fixture(scope="session")
def synthetic_frame(synthetic_files):
    from fraud.data import load_transactions

    return load_transactions(synthetic_files[0])
