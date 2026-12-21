from collections.abc import Callable
from logging import Logger

import numpy as np

from indi.extensions.get_eigensystem import get_eigensystem


def test_get_eigensystem(make_results_settings: Callable[..., dict], logger: Logger):
    """Return ascending eigenvalues, count negative ones and replace them with a tiny positive value."""
    results_settings = make_results_settings()
    tensor = np.zeros((1, 1, 2, 3, 3))
    tensor[0, 0, 0] = np.diag([2e-3, 1e-3, 0.5e-3])
    # second voxel has one negative eigenvalue
    tensor[0, 0, 1] = np.diag([2e-3, 1e-3, -0.5e-3])
    mask_3c = np.ones((1, 1, 2))
    info = {"n_slices": 1, "img_size": (1, 2)}
    average_images = np.zeros((1, 1, 2))

    dti, info = get_eigensystem(
        {"tensor": tensor}, np.array([0]), info, average_images, results_settings, mask_3c, logger
    )

    assert np.allclose(dti["eigenvalues"][0, 0, 0], [0.5e-3, 1e-3, 2e-3])
    assert dti["eigenvalues"][0, 0, 1, 0] == np.spacing(1)
    assert np.allclose(dti["eigenvalues"][0, 0, 1, 1:], [1e-3, 2e-3])
    assert info["n_negative_eigenvalues"] == 1
    assert np.array_equal(dti["negative_eigenvalues"], [[[0, 1]]])
