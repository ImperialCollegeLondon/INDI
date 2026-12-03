import logging
from logging import Logger
from typing import NamedTuple

import numpy as np
import pytest
from pytest import LogCaptureFixture, MonkeyPatch

from indi.extensions import ha_line_profiles

RADIUS_EPI = 30
N_LINE_PROFILE_POINTS = 50

# The phantom's slices: 0 has an endocardium, 1 does not
SLICES = [pytest.param(0, id="with_endo"), pytest.param(1, id="without_endo")]
DISTANCE_MAPS = ["distance_endo_maps", "distance_epi_maps", "distance_transmural_maps"]


def _circle_contour(center_x: int, center_y: int, radius: int, n_points: int = 360) -> np.ndarray:
    """Create integer contour coordinates for a circle."""
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    xs = (center_x + radius * np.cos(angles)).astype(np.int32)
    ys = (center_y + radius * np.sin(angles)).astype(np.int32)
    return np.column_stack((xs, ys))


class HaPhantom(NamedTuple):
    """Synthetic inputs for get_ha_line_profiles_and_distance_maps."""

    ha: np.ndarray
    mask_3c: np.ndarray
    lv_centres: dict
    slices: list[int]
    segmentation: dict
    info: dict
    average_images: np.ndarray


class HaResult(NamedTuple):
    """Named outputs of get_ha_line_profiles_and_distance_maps."""

    ha_profiles: dict
    wall_thickness: dict
    bullseye_maps: np.ndarray
    distance_endo_maps: np.ndarray
    distance_epi_maps: np.ndarray
    distance_transmural_maps: np.ndarray
    summary: dict


@pytest.fixture
def ha_phantom() -> HaPhantom:
    """Two-slice disc phantom: slice 0 has an endocardium, slice 1 does not."""
    image_height = image_width = 101
    centre = (50, 50)  # (y, x)
    slices = [0, 1]

    yy, xx = np.meshgrid(np.arange(image_height), np.arange(image_width), indexing="ij")
    radial_distance = np.sqrt((xx - centre[1]) ** 2 + (yy - centre[0]) ** 2)

    # Radial gradient, so there are HA values inside the mask
    ha = np.broadcast_to(radial_distance, (len(slices), image_height, image_width)).copy()

    mask_3c = np.zeros((len(slices), image_height, image_width), dtype=np.uint8)
    mask_3c[:, radial_distance <= RADIUS_EPI] = 1  # Myocardium labelled as 1

    return HaPhantom(
        ha=ha,
        mask_3c=mask_3c,
        lv_centres={0: centre, 1: centre},  # (y, x) per slice
        slices=slices,
        # Slice 0 has a non-empty endocardium, slice 1 an empty one
        segmentation={
            0: {"endocardium": np.array([1])},
            1: {"endocardium": np.array([])},
        },
        info={"pixel_spacing": (1.0, 1.0)},
        average_images=np.zeros_like(ha),  # Required input, but not used by any assertion
    )


@pytest.fixture
def fake_contours(monkeypatch: MonkeyPatch, ha_phantom: HaPhantom) -> np.ndarray:
    """Replace contour detection and spline fitting with deterministic circles.

    Returns the epicardial contour, which sets the expected number of line profiles.
    """
    centre_y, centre_x = ha_phantom.lv_centres[0]
    epi_contour = _circle_contour(centre_x, centre_y, RADIUS_EPI, n_points=360)
    endo_contour = _circle_contour(centre_x, centre_y, RADIUS_EPI // 3, n_points=180)

    def fake_get_sa_contours(mask_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Return epi, endo contours (x, y pairs)
        return epi_contour, endo_contour

    def fake_get_epi_contour(mask_uint8: np.ndarray) -> np.ndarray:
        return epi_contour

    def fake_spline_interpolate_contour(
        contour: np.ndarray,
        n_points: int,
        join_ends: bool = False,
    ) -> np.ndarray:
        # Return a denser version of the provided contour (float)
        if contour.shape[0] == 0:
            return contour
        idxs = np.linspace(0, contour.shape[0] - 1, n_points).astype(int)
        return contour[idxs].astype(float)

    monkeypatch.setattr(ha_line_profiles, "get_sa_contours", fake_get_sa_contours)
    monkeypatch.setattr(ha_line_profiles, "get_epi_contour", fake_get_epi_contour)
    monkeypatch.setattr(ha_line_profiles, "spline_interpolate_contour", fake_spline_interpolate_contour)
    return epi_contour


@pytest.fixture
def ha_result(
    ha_phantom: HaPhantom,
    fake_contours: np.ndarray,
    results_settings: dict,
    logger: Logger,
    caplog: LogCaptureFixture,
) -> HaResult:
    """Run the function under test on the phantom."""
    caplog.set_level(logging.DEBUG, logger=logger.name)
    return HaResult(
        *ha_line_profiles.get_ha_line_profiles_and_distance_maps(
            HA=ha_phantom.ha,
            lv_centres=ha_phantom.lv_centres,
            slices=ha_phantom.slices,
            mask_3c=ha_phantom.mask_3c,
            segmentation=ha_phantom.segmentation,
            settings=results_settings,
            info=ha_phantom.info,
            average_images=ha_phantom.average_images,
            logger=logger,
            ventricle="LV",
        )
    )


def test_returns_entry_per_slice(ha_result: HaResult, ha_phantom: HaPhantom):
    """Each per-slice dict output has one entry per processed slice."""
    expected_slices = set(ha_phantom.slices)
    assert set(ha_result.ha_profiles) == expected_slices
    assert set(ha_result.wall_thickness) == expected_slices
    assert set(ha_result.summary) == expected_slices


@pytest.mark.parametrize("map_name", ["bullseye_maps", *DISTANCE_MAPS])
def test_maps_match_mask_shape(ha_result: HaResult, ha_phantom: HaPhantom, map_name: str):
    """Each map output has the same shape as the mask."""
    assert getattr(ha_result, map_name).shape == ha_phantom.mask_3c.shape


@pytest.mark.parametrize("slice_index", SLICES)
def test_line_profile_matrix_shape(ha_result: HaResult, fake_contours: np.ndarray, slice_index: int):
    """There is one line profile per epicardial point, each resampled to a fixed length."""
    lp_matrix = ha_result.ha_profiles[slice_index]["lp_matrix"]
    assert lp_matrix.shape == (fake_contours.shape[0], N_LINE_PROFILE_POINTS)


@pytest.mark.parametrize("slice_index", SLICES)
def test_wall_thickness_one_value_per_epi_point(ha_result: HaResult, fake_contours: np.ndarray, slice_index: int):
    """There is one wall-thickness value per epicardial point."""
    assert len(ha_result.wall_thickness[slice_index]["wt"]) == fake_contours.shape[0]


@pytest.mark.parametrize("slice_index", SLICES)
@pytest.mark.parametrize("map_name", DISTANCE_MAPS)
def test_distance_maps_nan_outside_mask(ha_result: HaResult, ha_phantom: HaPhantom, map_name: str, slice_index: int):
    """Distance maps are NaN everywhere outside the myocardium."""
    outside_mask = ha_phantom.mask_3c[slice_index] == 0
    assert np.all(np.isnan(getattr(ha_result, map_name)[slice_index][outside_mask]))


@pytest.mark.parametrize("slice_index", SLICES)
@pytest.mark.parametrize("map_name", DISTANCE_MAPS)
def test_distance_maps_finite_inside_mask(ha_result: HaResult, ha_phantom: HaPhantom, map_name: str, slice_index: int):
    """Distance maps contain at least some finite values inside the myocardium."""
    inside_mask = ha_phantom.mask_3c[slice_index] != 0
    assert np.isfinite(getattr(ha_result, map_name)[slice_index][inside_mask]).any()


@pytest.mark.parametrize("slice_index", SLICES)
def test_summary_contains_statistics(ha_result: HaResult, slice_index: int):
    """The transmural summary has the profile statistics and the linear-fit results."""
    summary = ha_result.summary[slice_index]
    for key in ("median", "q25", "q75", "iqr", "r_sq", "slope", "y_pred"):
        assert key in summary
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
