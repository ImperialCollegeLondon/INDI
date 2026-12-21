from logging import Logger
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

from indi.extensions.extensions import (
    get_cylindrical_coordinates_short_axis,
    get_snr_maps,
)

# The phantom data is single slice, so the only valid slice index is 0
SLICE_IDX = 0

SIMULATED_GAIN = 1000
SNR_TRUE = 20
LV_MYOCARDIAL_NOISE_TRUE = SIMULATED_GAIN / SNR_TRUE

# Key of the b=0 image in the SNR and noise maps: "<b_value>_<direction components>"
B0_NOISE_KEY = "0_0.58_0.58_0.58"


class SnrResult(NamedTuple):
    """Outputs of get_snr_maps used by the tests, keyed by slice index."""

    noise: dict
    snr: dict


@pytest.fixture(scope="module")
def snr_result(mask_3c: np.ndarray, data_dir: Path, logger: Logger) -> SnrResult:
    """Run get_snr_maps on data simulated with SNR 20."""
    # Here I am loading data created by create_dwi_dicoms.py in DTI_numerical_phantom_3D repo
    # Load table with pixel values, b_values and directions
    # I am going to load data simulated with an SNR of 20 in the myocardial wall
    data = pd.read_pickle(data_dir / "cdti_table_snr_20.zip")
    data["slice_position"] = "0.0"
    data["b_value_original"] = data["b_value"]
    data["slice_integer"] = SLICE_IDX
    data["diffusion_direction"] = data["direction"]

    slices = [SLICE_IDX]
    img_shape = data["image"][0].shape
    # Keep one average image per slice, with shape (num_slices, height, width).
    average_images = np.zeros((len(slices), *img_shape))

    snr, noise = get_snr_maps(data, mask_3c, average_images, slices, {"debug": False}, logger)
    return SnrResult(noise=noise, snr=snr)


def test_get_snr_maps_snr(snr_result: SnrResult, lv_myocardium: np.ndarray):
    """Check the LV myocardium SNR matches the simulated SNR."""
    snr_map = snr_result.snr[SLICE_IDX][B0_NOISE_KEY]
    median_snr = np.nanmedian(snr_map[lv_myocardium[SLICE_IDX]])
    assert np.allclose(median_snr, SNR_TRUE, atol=0.25 * SNR_TRUE)


def test_get_snr_maps_noise(snr_result: SnrResult, lv_myocardium: np.ndarray):
    """Check the LV myocardium noise matches the simulated value."""
    noise_mat = snr_result.noise[SLICE_IDX][B0_NOISE_KEY]
    noise_lv_calculated = np.mean(noise_mat[lv_myocardium[SLICE_IDX]])
    assert np.allclose(
        noise_lv_calculated,
        LV_MYOCARDIAL_NOISE_TRUE,
        atol=LV_MYOCARDIAL_NOISE_TRUE * 0.5,
    )


@pytest.fixture(scope="module")
def cardiac_coordinates_true(data_dir: Path) -> dict[str, np.ndarray]:
    """Phantom reference cardiac coordinates."""
    with np.load(data_dir / "cardiac_coordinates.npz") as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="module")
def cardiac_coordinates_calculated(mask_3c: np.ndarray) -> dict[str, np.ndarray]:
    """Cardiac coordinates computed from the mask."""
    return get_cylindrical_coordinates_short_axis(mask_3c)


@pytest.mark.parametrize(
    ("calculated_key", "true_key"),
    [
        ("long", "longitudinal_component"),
        ("circ", "circumferential_component"),
        ("radi", "radial_component"),
    ],
)
def test_get_cylindrical_coordinates_short_axis(
    lv_myocardium: np.ndarray,
    cardiac_coordinates_true: dict[str, np.ndarray],
    cardiac_coordinates_calculated: dict[str, np.ndarray],
    calculated_key: str,
    true_key: str,
):
    """Confirm cardiac coordinate vectors match phantom references in the LV myocardium."""
    # Add an axis so the mask broadcasts over the XYZ vector components
    lv_mask = lv_myocardium[..., np.newaxis]
    expected = lv_mask * cardiac_coordinates_true[true_key]
    actual = lv_mask * cardiac_coordinates_calculated[calculated_key]
    assert np.allclose(expected, actual)
