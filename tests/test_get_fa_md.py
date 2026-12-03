from logging import Logger

import numpy as np
import pytest
from scipy.stats import moment

from indi.extensions.get_fa_md import get_fa_md


def _analytic_metrics() -> dict[str, np.ndarray]:
    """Analytic ground truth for the phantom eigenvalues."""
    e1, e2, e3 = (2 * 1e-3, 1 * 1e-3, 0.5 * 1e-3)
    eigv = np.array([[[e1, e2, e3]]])

    second_moment = moment(eigv, moment=2, axis=-1)
    third_moment = moment(eigv, moment=3, axis=-1)

    return {
        "MD": (e1 + e2 + e3) / 3,
        "FA": np.sqrt(1 / 2)
        * (np.sqrt((e1 - e2) ** 2 + (e2 - e3) ** 2 + (e3 - e1) ** 2) / np.sqrt(e1**2 + e2**2 + e3**2)),
        "mode": np.sqrt(2) * third_moment * second_moment ** (-3 / 2),
        "Frobenius norm": np.linalg.norm(eigv, axis=-1),
        "magnitude anisotropy": np.sqrt(3 * second_moment),
    }


EXPECTED = _analytic_metrics()


@pytest.fixture
def fa_md_result(mask_3c: np.ndarray, tensor_true: np.ndarray, logger: Logger) -> dict:
    """Run get_fa_md once on the phantom tensor, keyed by metric name."""
    eigenvalues, _ = np.linalg.eigh(np.nan_to_num(tensor_true))
    md, fa, mode, frob_norm, mag_anisotropy, _ = get_fa_md(eigenvalues, {}, mask_3c, [0], logger)
    return {
        "MD": md,
        "FA": fa,
        "mode": mode,
        "Frobenius norm": frob_norm,
        "magnitude anisotropy": mag_anisotropy,
    }


@pytest.mark.parametrize("metric", ["MD", "FA", "mode", "Frobenius norm", "magnitude anisotropy"])
def test_get_fa_md(metric: str, fa_md_result: dict, mask_3c: np.ndarray):
    """Verify FA and MD calculations against phantom ground truth."""
    values = fa_md_result[metric][mask_3c == 1]
    assert np.allclose(np.mean(values), EXPECTED[metric]), f"Unexpected {metric} mean"
    assert np.allclose(np.std(values), 0.0), f"Unexpected {metric} standard deviation"
