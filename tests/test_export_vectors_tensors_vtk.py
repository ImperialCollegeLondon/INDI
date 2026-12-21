from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyvista as pv

from indi.extensions.export_vectors_tensors_vtk import export_vectors_tensors_vtk

# every scalar map that export_vectors_tensors_vtk reads from dti
SCALAR_MAPS = ["ha", "ta", "e2a", "md", "fa", "s0", "mode", "frob_norm", "mag_anisotropy", "bullseye"]
SCALAR_MAPS += ["distance_endo", "distance_epi", "distance_transmural"]


def test_export_vectors_tensors_vtk(make_results_settings: Callable[..., dict]):
    """Save the eigenvectors, tensor and scalar maps to eigensystem.vtk, with one cell per voxel."""
    results_settings = make_results_settings()
    shape = (1, 2, 3)
    values = np.arange(6.0).reshape(shape)
    dti = {name: values for name in SCALAR_MAPS}
    # every eigenvector matrix is the identity, so the primary eigenvector is +z
    dti["eigenvectors"] = np.broadcast_to(np.eye(3), shape + (3, 3))
    dti["tensor"] = np.broadcast_to(np.eye(3), shape + (3, 3))
    info = {"pixel_spacing": (1.0, 1.0), "slice_spacing": 8.0}

    export_vectors_tensors_vtk(dti, info, results_settings, np.ones(shape), np.zeros(shape))

    data_folder = Path(results_settings["results"]) / "data"
    assert (data_folder / "primary_eigenvectors.ply").exists()
    mesh = pv.read(data_folder / "eigensystem.vtk")
    assert mesh.n_cells == values.size
    assert {"FA", "MD", "HA", "mask", "primary_evs", "diff_tensor"} <= set(mesh.cell_data)
    assert np.array_equal(mesh.cell_data["FA"], [0.0, 3.0, 1.0, 4.0, 2.0, 5.0])
    # vectors are rotated into the display frame, which flips z
    assert np.allclose(mesh.cell_data["primary_evs"], [0, 0, -1])
