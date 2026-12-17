from logging import Logger
from pathlib import Path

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

# (row, col) centre of the phantom LV in mask_3c
PHANTOM_LV_CENTRE = (64, 128)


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


def test_get_snr_maps(mask_3c: np.ndarray, data_dir: Path, logger: Logger):
    """Check SNR maps and noise estimates computed from simulated data."""
    # Here I am loading data created by create_dwi_dicoms.py in DTI_numerical_phantom_3D repo
    # Load table with pixel values, b_values and directions
    # I am going to load data simulated with an SNR of 20 in the myocardial wall
    data = pd.read_pickle(data_dir / "cdti_table_snr_20.zip")
    data["slice_position"] = np.repeat(["0.0"], len(data))
    data["b_value_original"] = data["b_value"]
    data["slice_integer"] = 0
    data["diffusion_direction"] = data["direction"]

    simulated_gain = 1000
    snr_true = 20
    lv_myocardial_noise_true = simulated_gain / snr_true

    settings = {"debug": False}

    info = {}

    # Slice index for testing
    slices = [0]

    img_shape = data["image"][0].shape
    # Keep one average image per slice, with shape (num_slices, height, width).
    average_images = np.zeros((1, img_shape[0], img_shape[1]))

    _, noise_calculated, snr_b0_lv_calculated, _ = get_snr_maps(
        data, mask_3c, average_images, slices, settings, logger, info
    )

    # Check if SNR in the LV myo matches the simulated SNR
    assert np.allclose(snr_b0_lv_calculated[0]["median"], snr_true, atol=0.5 * snr_true)

    # Check also if the noise in the LV myocardium matches the simulated value
    noise_mat = noise_calculated[0]["0_0.58_0.58_0.58"]
    noise_lv_calculated = np.mean(noise_mat[mask_3c[0] == 1])
    assert np.allclose(
        noise_lv_calculated,
        lv_myocardial_noise_true,
        atol=lv_myocardial_noise_true * 0.5,
    )


def test_get_cylindrical_coordinates_short_axis(mask_3c: np.ndarray, data_dir: Path):
    """Confirm cardiac coordinate vectors match phantom references."""
    # Repeat mask 3 times for XYZ vector components
    mask_xyz = np.repeat(mask_3c[..., np.newaxis], 3, axis=3)
    mask_xyz[mask_xyz == 2] = 0

    # Load phantom cardiac coordinates
    with np.load(data_dir / "cardiac_coordinates.npz") as data:
        cardiac_coordinates = {key: data[key] for key in data.files}
    long_true = mask_xyz * cardiac_coordinates["longitudinal_component"]
    circ_true = mask_xyz * cardiac_coordinates["circumferential_component"]
    radial_true = mask_xyz * cardiac_coordinates["radial_component"]

    local_cardiac_coordinates = get_cylindrical_coordinates_short_axis(mask_3c)
    long_calculated = mask_xyz * local_cardiac_coordinates["long"]
    circ_calculated = mask_xyz * local_cardiac_coordinates["circ"]
    radial_calculated = mask_xyz * local_cardiac_coordinates["radi"]

    assert np.allclose(long_true, long_calculated)
    assert np.allclose(circ_true, circ_calculated)
    assert np.allclose(radial_true, radial_calculated)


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
