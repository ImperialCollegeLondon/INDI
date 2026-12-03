from logging import Logger
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from indi.extensions.extensions import (
    get_cylindrical_coordinates_short_axis,
    get_snr_maps,
)

# The phantom data is single slice, so the only valid slice index is 0
SLICE_IDX = 0

# Labels in mask_3c (0 is background)
LV_MYOCARDIUM_LABEL = 1
RV_LABEL = 2

SIMULATED_GAIN = 1000
SNR_TRUE = 20
LV_MYOCARDIAL_NOISE_TRUE = SIMULATED_GAIN / SNR_TRUE

# Key of the b=0 image in the noise maps: "<b_value>_<direction components>"
B0_NOISE_KEY = "0_0.58_0.58_0.58"


@pytest.fixture
def snr_result(mask_3c: np.ndarray, data_dir: Path, logger: Logger) -> tuple[dict, dict]:
    """Return (noise, SNR b0 LV) outputs of get_snr_maps on data simulated with SNR 20."""
    # Here I am loading data created by create_dwi_dicoms.py in DTI_numerical_phantom_3D repo
    # Load table with pixel values, b_values and directions
    # I am going to load data simulated with an SNR of 20 in the myocardial wall
    data = pd.read_pickle(data_dir / "cdti_table_snr_20.zip")
    data["slice_position"] = np.repeat(["0.0"], len(data))
    data["b_value_original"] = data["b_value"]
    data["slice_integer"] = SLICE_IDX
    data["diffusion_direction"] = data["direction"]

    slices = [SLICE_IDX]
    img_shape = data["image"][0].shape
    # Keep one average image per slice, with shape (num_slices, height, width).
    average_images = np.zeros((len(slices), *img_shape))

    _, noise_calculated, snr_b0_lv_calculated, _ = get_snr_maps(
        data, mask_3c, average_images, slices, {"debug": False}, logger, {}
    )
    return noise_calculated, snr_b0_lv_calculated


def test_get_snr_maps_snr(snr_result: tuple[dict, dict]):
    """Check the LV myocardium SNR matches the simulated SNR."""
    _, snr_b0_lv_calculated = snr_result
    assert np.allclose(snr_b0_lv_calculated[SLICE_IDX]["median"], SNR_TRUE, atol=0.5 * SNR_TRUE)


def test_get_snr_maps_noise(snr_result: tuple[dict, dict], mask_3c: np.ndarray):
    """Check the LV myocardium noise matches the simulated value."""
    noise_calculated, _ = snr_result
    noise_mat = noise_calculated[SLICE_IDX][B0_NOISE_KEY]
    noise_lv_calculated = np.mean(noise_mat[mask_3c[SLICE_IDX] == LV_MYOCARDIUM_LABEL])
    assert np.allclose(
        noise_lv_calculated,
        LV_MYOCARDIAL_NOISE_TRUE,
        atol=LV_MYOCARDIAL_NOISE_TRUE * 0.5,
    )


@pytest.fixture
def mask_xyz(mask_3c: np.ndarray) -> np.ndarray:
    """Myocardium mask repeated for XYZ vector components."""
    mask = np.repeat(mask_3c[..., np.newaxis], 3, axis=3)
    mask[mask == RV_LABEL] = 0
    return mask


@pytest.fixture
def cardiac_coordinates_true(data_dir: Path) -> dict[str, np.ndarray]:
    """Phantom reference cardiac coordinates."""
    with np.load(data_dir / "cardiac_coordinates.npz") as data:
        return {key: data[key] for key in data.files}


@pytest.fixture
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
    mask_xyz: np.ndarray,
    cardiac_coordinates_true: dict[str, np.ndarray],
    cardiac_coordinates_calculated: dict[str, np.ndarray],
    calculated_key: str,
    true_key: str,
):
    """Confirm cardiac coordinate vectors match phantom references."""
    expected = mask_xyz * cardiac_coordinates_true[true_key]
    actual = mask_xyz * cardiac_coordinates_calculated[calculated_key]
    assert np.allclose(expected, actual)
