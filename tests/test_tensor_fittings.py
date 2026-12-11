from collections.abc import Callable
from logging import Logger
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from indi.extensions.tensor_fittings import dipy_tensor_fit

# The phantom data is single slice, so the only valid slice index is 0
SLICE_IDX = 0


@pytest.fixture(scope="module")
def tensor_fit_data(data_dir: Path) -> pd.DataFrame:
    """Noiseless DTI_numerical_phantom_3D table with the columns dipy_tensor_fit expects.

    Module-scoped as dipy_tensor_fit only reads ``data``.
    """
    # Here I am loading data from DTI_numerical_phantom_3D repo
    # Load table with pixel values, b_values and directions
    table = pd.read_pickle(data_dir / "cdti_table.zip")
    data = table.rename(columns={"direction": "diffusion_direction"})
    data["slice_position"] = "0.0"
    data["slice_integer"] = SLICE_IDX
    data["to_be_removed"] = False
    data["bmatrix"] = None
    return data


@pytest.mark.parametrize("debug", [True, False])
@pytest.mark.parametrize("method", ["NLLS", "LS", "WLS", "RESTORE", "RNLLS", "RWLS"])
def test_dipy_tensor_fit(
    debug: bool,
    method: str,
    logger: Logger,
    mask_3c: np.ndarray,
    tensor_true: np.ndarray,
    tensor_fit_data: pd.DataFrame,
    make_results_settings: Callable[..., dict],
):
    """Fit tensors to noiseless phantom data and compare with the ground truth."""
    slices = [SLICE_IDX]
    # dipy_tensor_fit writes fitting statistics into info, so build it fresh for each test
    info = {"img_size": tensor_fit_data["image"][0].shape, "n_slices": len(slices)}
    average_images = {SLICE_IDX: tensor_fit_data["image"].mean(axis=0)}

    tensor, _, _, residuals_map, _, _, _ = dipy_tensor_fit(
        slices=slices,
        data=tensor_fit_data,
        info=info,
        settings=make_results_settings(debug=debug),
        mask_3c=mask_3c,
        average_images=average_images,
        logger=logger,
        method=method,
        quick_mode=False,
    )

    # Compare tensors, ignoring voxels that are NaN in either
    mask = ~(np.isnan(tensor) | np.isnan(tensor_true))
    assert np.allclose(tensor[mask], tensor_true[mask], atol=1e-2)

    # Because there is no noise, the residuals should be very small
    residuals = residuals_map[SLICE_IDX]
    assert np.isclose(np.median(residuals[~np.isnan(residuals)]), 0, atol=1e-1)
