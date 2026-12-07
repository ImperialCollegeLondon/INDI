from logging import Logger

import numpy as np
import pytest

from indi.extensions.get_tensor_orientation_maps import get_tensor_orientation_maps


@pytest.mark.parametrize("helix_angle", [-60, 45])
def test_get_tensor_orientation_maps(helix_angle: float, logger: Logger):
    """Measure HA, TA and E2A in the LV and set them to NaN everywhere else."""
    # two LV voxels and one background voxel, all with the same cardiac coordinate frame
    mask_3c = np.array([[[1, 1, 0]]])
    shape = mask_3c.shape + (3,)
    circ = np.broadcast_to([1.0, 0.0, 0.0], shape)
    radi = np.broadcast_to([0.0, 1.0, 0.0], shape)
    long = np.broadcast_to([0.0, 0.0, 1.0], shape)
    local_cardiac_coordinates = {"circ": circ, "radi": radi, "long": long}

    # primary eigenvector tilted from circumferential towards longitudinal by the helix angle,
    # secondary eigenvector along the radial direction
    angle = np.deg2rad(helix_angle)
    primary = np.cos(angle) * circ + np.sin(angle) * long
    secondary = radi
    eigenvectors = np.stack((np.cross(primary, secondary), secondary, primary), axis=-1)

    dti = {"eigenvectors": eigenvectors}
    ha, ta, e2a, _ = get_tensor_orientation_maps(
        np.array([0]), mask_3c, local_cardiac_coordinates, dti, {}, {}, logger
    )

    lv = mask_3c == 1
    assert np.allclose(ha[lv], helix_angle)
    assert np.allclose(ta[lv], 0)
    assert np.allclose(e2a[lv], 90)
    for angle_map in (ha, ta, e2a):
        assert np.all(np.isnan(angle_map[~lv]))
