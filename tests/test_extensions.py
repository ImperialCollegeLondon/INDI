from logging import Logger
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import ListedColormap

from indi.extensions.extensions import (
    create_2d_montage,
    get_cardiac_coordinates_short_axis,
    get_colourmaps,
    get_cylindrical_coordinates_short_axis,
    get_lv_segments,
    get_snr_maps,
    get_window,
    reshape_tensor_from_6_to_3x3,
)

# The phantom data is single slice, so the only valid slice index is 0
SLICE_IDX = 0

# (row, col) centre of the phantom LV in mask_3c
PHANTOM_LV_CENTRE = (64, 128)

SIMULATED_GAIN = 1000
SNR_TRUE = 20
LV_MYOCARDIAL_NOISE_TRUE = SIMULATED_GAIN / SNR_TRUE

# Key of the b=0 image in the noise maps: "<b_value>_<direction components>"
B0_NOISE_KEY = "0_0.58_0.58_0.58"


def _phantom_segmentation() -> dict:
    """Return a circular epicardium just outside the phantom LV, and two insertion points in the LV wall.

    Points are (x, y) = (col, row), at angles measured from +x towards +rows.
    """
    row, col = PHANTOM_LV_CENTRE

    def point(angle_deg: float, radius: float) -> np.ndarray:
        angle = np.deg2rad(angle_deg)
        return np.array([col + radius * np.cos(angle), row + radius * np.sin(angle)])

    epicardium = np.array([point(angle, 28.5) for angle in range(361)])
    return {0: {"epicardium": epicardium, "anterior_ip": point(245, 22), "inferior_ip": point(125, 22)}}


class SnrResult(NamedTuple):
    """Outputs of get_snr_maps used by the tests, keyed by slice index."""

    noise: dict
    snr_b0_lv: dict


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

    _, noise, snr_b0_lv, _ = get_snr_maps(data, mask_3c, average_images, slices, {"debug": False}, logger, {})
    return SnrResult(noise=noise, snr_b0_lv=snr_b0_lv)


def test_get_snr_maps_snr(snr_result: SnrResult):
    """Check the LV myocardium SNR matches the simulated SNR."""
    assert np.allclose(snr_result.snr_b0_lv[SLICE_IDX]["median"], SNR_TRUE, atol=0.5 * SNR_TRUE)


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


def test_get_cardiac_coordinates_short_axis(mask_3c: np.ndarray, data_dir: Path):
    """Find the LV centre and match the phantom cardiac coordinates."""
    segmentation = _phantom_segmentation()
    local_cardiac_coordinates, lv_centres, _ = get_cardiac_coordinates_short_axis(
        mask_3c, segmentation, np.array([0]), 1, {"debug": False}, {}, np.array([]), {}
    )

    assert np.array_equal(lv_centres, [PHANTOM_LV_CENTRE])
    lv = mask_3c == 1
    with np.load(data_dir / "cardiac_coordinates.npz") as data:
        assert np.allclose(local_cardiac_coordinates["long"][lv], data["longitudinal_component"][lv])
        # circ and radi come from a discretised epicardium, so allow a small error
        assert np.allclose(local_cardiac_coordinates["circ"][lv], data["circumferential_component"][lv], atol=0.02)
        assert np.allclose(local_cardiac_coordinates["radi"][lv], data["radial_component"][lv], atol=0.02)


def test_get_lv_segments(mask_3c: np.ndarray, logger: Logger):
    """Label the LV with segments 1 to 12 and leave everything else as NaN."""
    segmentation = _phantom_segmentation()
    _, lv_centres, phi_matrix = get_cardiac_coordinates_short_axis(
        mask_3c, segmentation, np.array([0]), 1, {"debug": False}, {}, np.array([]), {}
    )

    segments = get_lv_segments(segmentation, phi_matrix, mask_3c, lv_centres, np.array([0]), logger)

    lv = mask_3c == 1
    assert set(np.unique(segments[lv])) == set(range(1, 13))
    assert np.all(np.isnan(segments[~lv]))


def test_get_colourmaps():
    """Load the four custom colour maps."""
    colourmaps = get_colourmaps()

    assert set(colourmaps) == {"MD", "FA", "abs_E2A", "HA"}
    assert all(isinstance(colourmap, ListedColormap) for colourmap in colourmaps.values())


def test_get_window():
    """Return the mean +/- 3 standard deviations of the masked pixels."""
    img = np.array([[10.0, 12.0], [14.0, 100.0]])
    # the 100 is outside the mask, so it is ignored
    mask = np.array([[1, 1], [1, 0]])
    std = np.std([10.0, 12.0, 14.0])

    vmin, vmax = get_window(img, mask)

    assert vmin == pytest.approx(12 - 3 * std)
    assert vmax == pytest.approx(12 + 3 * std)


def test_create_2d_montage():
    """Tile images ten per row, filling the last row with blank tiles."""
    # 11 images of 2x3 pixels, image i filled with the value i + 1
    img_stack = np.arange(1, 12)[:, np.newaxis, np.newaxis] * np.ones((11, 2, 3))

    montage = create_2d_montage(img_stack)

    assert montage.shape == (2 * 2, 10 * 3)
    # first tile, last tile of the first row, the 11th image and a blank tile
    assert np.all(montage[0:2, 0:3] == 1)
    assert np.all(montage[0:2, 27:30] == 10)
    assert np.all(montage[2:4, 0:3] == 11)
    assert np.all(montage[2:4, 3:6] == 0)


def test_reshape_tensor_from_6_to_3x3():
    """Expand (Dxx, Dxy, Dxz, Dyy, Dyz, Dzz) into the full symmetric 3x3 tensor."""
    d6 = np.array([1, 2, 3, 4, 5, 6]).reshape((1, 1, 1, 6))

    d33 = reshape_tensor_from_6_to_3x3(d6)

    assert np.array_equal(d33[0, 0, 0], [[1, 2, 3], [2, 4, 5], [3, 5, 6]])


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
