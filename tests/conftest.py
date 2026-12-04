import logging
from logging import Logger
from pathlib import Path

import numpy as np
import pytest

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def logger() -> Logger:
    """Provide a logger instance for tests."""
    return logging.getLogger("test_logger")


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Provide the directory containing shared test data."""
    return DATA_DIR


def _load_read_only(path: Path, key: str) -> np.ndarray:
    """Load an array from an ``.npz`` file and make it read-only.

    Session-scoped arrays are shared between tests, so any accidental in-place
    write raises instead of silently affecting later tests.
    """
    with np.load(path) as data:
        array = data[key]
    array.flags.writeable = False
    return array


@pytest.fixture(scope="session")
def tensor_true(data_dir: Path) -> np.ndarray:
    """Load the shared ground-truth tensor (read-only)."""
    return _load_read_only(data_dir / "DT.npz", "DT")


@pytest.fixture(scope="session")
def mask_3c(data_dir: Path) -> np.ndarray:
    """Load the shared three-class phantom mask (read-only)."""
    # 0 background, 1 left ventricle, 2 right ventricle
    return _load_read_only(data_dir / "mask_3c.npz", "mask_3c")


@pytest.fixture(scope="session")
def lv_myocardium(mask_3c: np.ndarray) -> np.ndarray:
    """Boolean mask of the LV myocardium (label 1 in ``mask_3c``), read-only."""
    lv = mask_3c == 1
    lv.flags.writeable = False
    return lv


@pytest.fixture
def results_settings(tmp_path: Path) -> dict:
    """Create shared results/results_b and debug folders with their settings."""
    results_dir = tmp_path / "results"
    (results_dir / "results_b").mkdir(parents=True)
    debug_folder = tmp_path / "debug"
    debug_folder.mkdir()
    return {
        "results": str(results_dir),
        "debug_folder": str(debug_folder),
        "debug": False,
    }
