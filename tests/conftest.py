import logging
from collections.abc import Callable
from logging import Logger
from pathlib import Path
from typing import Any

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


@pytest.fixture(scope="session")
def make_results_settings(tmp_path_factory: pytest.TempPathFactory) -> Callable[..., dict]:
    """Return a factory for settings pointing at fresh results, data and debug folders.

    Each call creates new folders, so callers never share outputs. Keyword arguments
    override or extend the defaults, e.g. ``make_results_settings(debug=True)``.
    """

    def make(**overrides: Any) -> dict:
        base_dir = tmp_path_factory.mktemp("results_settings")
        results_dir = base_dir / "results"
        (results_dir / "results_b").mkdir(parents=True)
        (results_dir / "data").mkdir()
        debug_folder = base_dir / "debug"
        debug_folder.mkdir()
        return {
            "results": str(results_dir),
            "debug_folder": str(debug_folder),
            "debug": False,
        } | overrides

    return make
