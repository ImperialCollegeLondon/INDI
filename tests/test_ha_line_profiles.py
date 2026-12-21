from collections.abc import Callable
from logging import Logger
from typing import NamedTuple

import numpy as np
import pytest

from indi.extensions import ha_line_profiles

CENTRE = (50, 50)  # (y, x)
RADIUS_EPI = 30
N_LINE_PROFILE_POINTS = 50

IMAGE_SIZE = 101
# The phantom's slices: 0 has an endocardium, 1 does not
SLICES = [0, 1]
DISTANCE_MAPS = ["distance_endo_maps", "distance_epi_maps", "distance_transmural_maps"]


def _circle_contour(center_x: int, center_y: int, radius: int, n_points: int = 360) -> np.ndarray:
    """Create integer contour coordinates for a circle."""
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    xs = (center_x + radius * np.cos(angles)).astype(np.int32)
    ys = (center_y + radius * np.sin(angles)).astype(np.int32)
    return np.column_stack((xs, ys))


# Deterministic (x, y) contours standing in for OpenCV contour detection
EPI_CONTOUR = _circle_contour(CENTRE[1], CENTRE[0], RADIUS_EPI, n_points=360)
ENDO_CONTOUR = _circle_contour(CENTRE[1], CENTRE[0], RADIUS_EPI // 3, n_points=180)


def _fake_get_sa_contours(mask_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return EPI_CONTOUR, ENDO_CONTOUR


def _fake_get_epi_contour(mask_uint8: np.ndarray) -> np.ndarray:
    return EPI_CONTOUR


def _fake_spline_interpolate_contour(contour: np.ndarray, n_points: int, join_ends: bool = False) -> np.ndarray:
    # Return a denser version of the provided contour (float)
    if contour.shape[0] == 0:
        return contour
    idxs = np.linspace(0, contour.shape[0] - 1, n_points).astype(int)
    return contour[idxs].astype(float)


class HaResult(NamedTuple):
    """Named outputs of get_ha_line_profiles_and_distance_maps."""

    ha_profiles: dict
    wall_thickness: dict
    bullseye_maps: np.ndarray
    distance_endo_maps: np.ndarray
    distance_epi_maps: np.ndarray
    distance_transmural_maps: np.ndarray
    summary: dict


@pytest.fixture(scope="module")
def phantom_mask() -> np.ndarray:
    """Mask of a disc-shaped myocardium (label 1) repeated over each slice, read-only."""
    yy, xx = np.meshgrid(np.arange(IMAGE_SIZE), np.arange(IMAGE_SIZE), indexing="ij")
    disc = (yy - CENTRE[0]) ** 2 + (xx - CENTRE[1]) ** 2 <= RADIUS_EPI**2
    mask_3c = np.zeros((len(SLICES), IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    mask_3c[:, disc] = 1
    mask_3c.flags.writeable = False
    return mask_3c


@pytest.fixture(scope="module")
def ha_result(phantom_mask: np.ndarray, make_results_settings: Callable[..., dict], logger: Logger) -> HaResult:
    """Run the function under test once, with contour detection replaced by deterministic circles."""
    yy, xx = np.meshgrid(np.arange(IMAGE_SIZE), np.arange(IMAGE_SIZE), indexing="ij")
    # Radial gradient, so there are HA values inside the mask
    ha = np.broadcast_to(np.sqrt((xx - CENTRE[1]) ** 2 + (yy - CENTRE[0]) ** 2), phantom_mask.shape)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ha_line_profiles, "get_sa_contours", _fake_get_sa_contours)
        mp.setattr(ha_line_profiles, "get_epi_contour", _fake_get_epi_contour)
        mp.setattr(ha_line_profiles, "spline_interpolate_contour", _fake_spline_interpolate_contour)
        return HaResult(
            *ha_line_profiles.get_ha_line_profiles_and_distance_maps(
                HA=ha,
                lv_centres={0: CENTRE, 1: CENTRE},  # (y, x) per slice
                slices=SLICES,
                mask_3c=phantom_mask,
                # Slice 0 has a non-empty endocardium, slice 1 an empty one
                segmentation={0: {"endocardium": np.array([1])}, 1: {"endocardium": np.array([])}},
                settings=make_results_settings(),
                info={"pixel_spacing": (1.0, 1.0)},
                average_images=np.zeros(phantom_mask.shape),  # Required input, but not used by any assertion
                logger=logger,
                ventricle="LV",
            )
        )


def test_returns_entry_per_slice(ha_result: HaResult):
    """Each per-slice dict output has one entry per processed slice."""
    assert set(ha_result.ha_profiles) == set(SLICES)
    assert set(ha_result.wall_thickness) == set(SLICES)
    assert set(ha_result.summary) == set(SLICES)


def test_maps_match_mask_shape(ha_result: HaResult, phantom_mask: np.ndarray):
    """Each map output has the same shape as the mask."""
    for map_name in ["bullseye_maps", *DISTANCE_MAPS]:
        assert getattr(ha_result, map_name).shape == phantom_mask.shape, map_name


def test_one_profile_and_wall_thickness_per_epi_point(ha_result: HaResult):
    """Each slice has one line profile (resampled to a fixed length) and one wall thickness per epicardial point."""
    for slice_index in SLICES:
        lp_matrix = ha_result.ha_profiles[slice_index]["lp_matrix"]
        assert lp_matrix.shape == (len(EPI_CONTOUR), N_LINE_PROFILE_POINTS), slice_index
        assert len(ha_result.wall_thickness[slice_index]["wt"]) == len(EPI_CONTOUR), slice_index


def test_distance_maps_nan_outside_mask(ha_result: HaResult, phantom_mask: np.ndarray):
    """Distance maps are NaN everywhere outside the myocardium."""
    for map_name in DISTANCE_MAPS:
        for slice_index in SLICES:
            outside_mask = phantom_mask[slice_index] == 0
            assert np.all(np.isnan(getattr(ha_result, map_name)[slice_index][outside_mask])), (map_name, slice_index)


def test_distance_maps_finite_inside_mask(ha_result: HaResult, phantom_mask: np.ndarray):
    """Distance maps contain at least some finite values inside the myocardium."""
    for map_name in DISTANCE_MAPS:
        for slice_index in SLICES:
            inside_mask = phantom_mask[slice_index] != 0
            assert np.isfinite(getattr(ha_result, map_name)[slice_index][inside_mask]).any(), (map_name, slice_index)


def test_summary_contains_statistics(ha_result: HaResult):
    """The transmural summary has the profile statistics and the linear-fit results."""
    for slice_index in SLICES:
        summary = ha_result.summary[slice_index]
        for key in ("median", "q25", "q75", "iqr", "r_sq", "slope", "y_pred"):
            assert key in summary, (key, slice_index)
        assert isinstance(summary["median"], np.ndarray)
        # r_sq should be a scalar (float or convertible)
        assert np.isscalar(summary["r_sq"])


@pytest.mark.parametrize(
    ("angles", "expected"),
    [
        # Ensure angle series without jumps remains unchanged
        pytest.param([0, 10, 20, 25, 30], [0, 10, 20, 25, 30], id="no_jump"),
        # Ensure large angle jump nans-out subsequent values
        pytest.param([0, 10, 20, 120, 130], [0, 10, 20, np.nan, np.nan], id="jump_sets_rest_nan"),
    ],
)
def test_fix_angle_wrap(angles: list[float], expected: list[float]):
    """Values after a jump larger than ``angle_jump`` are set to NaN."""
    corrected_angles = ha_line_profiles.fix_angle_wrap(np.array(angles, float), angle_jump=45)
    np.testing.assert_array_equal(corrected_angles, expected)
