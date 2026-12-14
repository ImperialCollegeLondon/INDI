from logging import Logger

import numpy as np
import pandas as pd
import pytest

from indi.extensions.tensor_fittings import dipy_tensor_fit


@pytest.mark.parametrize("debug", [True, False])
@pytest.mark.parametrize("method", ["NLLS", "LS", "WLS", "RESTORE", "RNLLS", "RWLS"])
def test_dipy_tensor_fit(
    debug: bool,
    method: str,
    logger: Logger,
    mask_3c: np.ndarray,
    tensor_true: np.ndarray,
    tensor_fit_table: pd.DataFrame,
    results_settings: dict,
):
    """Run tensor fitting pipeline and compare with ground-truth tensors.

    Args:
        debug (bool): Whether to enable debug outputs in settings.
        method (str): Tensor fitting method under test.
        logger (Logger): Logger for diagnostics.
        mask_3c (np.ndarray): Segmentation mask used to select myocardium voxels.
        tensor_true (np.ndarray): Ground-truth tensor values for comparison.
        tensor_fit_table (pd.DataFrame): Diffusion measurements used for fitting.
        results_settings (dict): Output and fitting settings for the pipeline.
    """
    # For this test there is no noise, so SNR is infinite
    # Rename some columns to match what is expected in the function
    table = tensor_fit_table.rename(columns={"direction": "diffusion_direction"})
    table["slice_position"] = "0.0"
    table["slice_integer"] = 0
    table["to_be_removed"] = False
    table["bmatrix"] = None

    slices = [0]
    mean_image = np.mean(np.stack(np.array(table["image"])), axis=0)
    average_images = {0: mean_image}

    # Load default settings
    settings = results_settings
    # Override settings with test options
    settings["debug"] = debug
    settings["tensor_fit_method"] = method

    info = {
        "img_size": table["image"][0].shape,
        "n_slices": len(slices),
    }

    # Calculate tensors with DiPy functions
    tensor, _, _, residuals_map, _, _ = dipy_tensor_fit(
        slices=slices,
        data=table,
        info=info,
        settings=settings,
        mask_3c=mask_3c,
        average_images=average_images,
        logger=logger,
        method=settings["tensor_fit_method"],
        quick_mode=False,
    )

    # Assert that the tensors are the same
    mask = ~(np.isnan(tensor) | np.isnan(tensor_true))
    assert np.allclose(tensor[mask], tensor_true[mask], atol=1e-2)

    # Check if residuals are close to zero
    # Create a mask to ignore nan values
    mask = ~(np.isnan(residuals_map[0]))
    # Because there is no noise, I expect the residuals to be very small
    assert np.isclose(np.median(residuals_map[0][mask]), 0, atol=1e-1)
