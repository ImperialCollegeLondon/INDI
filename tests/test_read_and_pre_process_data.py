from logging import Logger
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from indi.extensions.read_data.read_and_pre_process_data import read_and_process_pandas

N_IMAGES = 3  # Dataframe rows in data.gz, one per image in images.h5
IMAGE_SHAPE = (2, 2)  # (height, width) in pixels
# DICOM metadata stored in the dataframe attrs; "Rows"/"Columns" are the image height/width in pixels
INFO = {"Rows": IMAGE_SHAPE[0], "Columns": IMAGE_SHAPE[1]}


def write_data_gz(folder: Path | str, columns: dict | None = None) -> pd.DataFrame:
    """Write a ``data.gz`` metadata dataframe with ``INFO`` attached in its attrs.

    Args:
        folder (Path | str): Destination directory.
        columns (dict | None): Dataframe columns. Defaults to ``N_IMAGES`` Siemens rows.

    Returns:
        pd.DataFrame: The dataframe written.
    """
    if columns is None:
        columns = {"Manufacturer": ["siemens"] * N_IMAGES, "some_col": np.arange(N_IMAGES)}
    df = pd.DataFrame(columns)
    df.attrs["info"] = INFO
    df.to_pickle(Path(folder) / "data.gz")
    return df


def write_images_h5(folder: Path | str, n: int) -> None:
    """Write an ``images.h5`` file containing ``n`` dummy images of ``IMAGE_SHAPE``."""
    images = np.arange(n * IMAGE_SHAPE[0] * IMAGE_SHAPE[1]).reshape(n, *IMAGE_SHAPE)
    with h5py.File(Path(folder) / "images.h5", "w") as hf:
        hf.create_dataset("pixel_values", data=images)


def write_database(folder: Path | str, columns: dict | None = None) -> None:
    """Write a ``data.gz`` and an ``images.h5`` with one image per dataframe row.

    Args:
        folder (Path | str): Destination directory.
        columns (dict | None): Dataframe columns, passed to ``write_data_gz``.
    """
    df = write_data_gz(folder, columns)
    write_images_h5(folder, n=len(df))


@pytest.fixture
def basic_settings(tmp_path: Path) -> dict:
    """Settings pointing at an empty diffusion_images folder."""
    dicom_folder = tmp_path / "diffusion_images"
    dicom_folder.mkdir()
    return {"dicom_folder": str(dicom_folder), "complex_data": False}


@pytest.fixture
def magnitude_settings(basic_settings: dict) -> dict:
    """Settings pointing at a magnitude-only database."""
    write_database(basic_settings["dicom_folder"])
    return basic_settings


@pytest.fixture
def mag_subfolder_settings(basic_settings: dict) -> dict:
    """Settings pointing at a folder with a ``mag`` database but no ``phase`` folder."""
    mag_folder = Path(basic_settings["dicom_folder"]) / "mag"
    mag_folder.mkdir()
    write_database(mag_folder)
    return basic_settings


@pytest.fixture
def complex_settings(mag_subfolder_settings: dict) -> dict:
    """Settings pointing at a folder with both ``mag`` and ``phase`` databases."""
    phase_folder = Path(mag_subfolder_settings["dicom_folder"]) / "phase"
    phase_folder.mkdir()
    write_database(phase_folder)
    return mag_subfolder_settings


def test_read_and_process_pandas_data_shape(logger: Logger, magnitude_settings: dict):
    """Magnitude-only load returns image-bearing data, an empty phase frame and an info dict."""
    data, data_phase, info = read_and_process_pandas(logger, magnitude_settings)

    assert isinstance(data, pd.DataFrame)
    assert data_phase.empty
    assert isinstance(info, dict)
    assert "image" in data.columns
    assert len(data) == N_IMAGES
    assert all(isinstance(image, np.ndarray) for image in data["image"])


def test_read_and_process_pandas_metadata_passthrough(logger: Logger, magnitude_settings: dict):
    """Metadata stored in the dataframe attrs is returned unchanged."""
    _, _, info = read_and_process_pandas(logger, magnitude_settings)

    assert info["Rows"] == INFO["Rows"]
    assert info["Columns"] == INFO["Columns"]


def test_read_and_process_pandas_infers_manufacturer(logger: Logger, magnitude_settings: dict):
    """Manufacturer is inferred from the data when absent from the metadata."""
    _, _, info = read_and_process_pandas(logger, magnitude_settings)

    assert info["manufacturer"] == "siemens"


def test_read_and_process_pandas_missing_data_gz(logger: Logger, basic_settings: dict):
    """Ensure missing data.gz raises FileNotFoundError."""
    # No data.gz file
    with pytest.raises(FileNotFoundError):
        read_and_process_pandas(logger, basic_settings)


def test_read_and_process_pandas_missing_images_h5(logger: Logger, basic_settings: dict):
    """Ensure missing images.h5 triggers an OSError."""
    write_data_gz(basic_settings["dicom_folder"])
    # No images.h5
    with pytest.raises(OSError):
        read_and_process_pandas(logger, basic_settings)


def test_read_and_process_pandas_complex_data_sets_flag(logger: Logger, complex_settings: dict):
    """Finding mag and phase folders switches ``complex_data`` on in the settings."""
    read_and_process_pandas(logger, complex_settings)

    assert complex_settings["complex_data"] is True


def test_read_and_process_pandas_complex_data_returns_data(logger: Logger, complex_settings: dict):
    """Complex load returns magnitude and phase dataframes with images and the inferred manufacturer."""
    data, phase_data, info = read_and_process_pandas(logger, complex_settings)

    assert isinstance(data, pd.DataFrame)
    assert isinstance(phase_data, pd.DataFrame)
    assert "image" in data.columns
    assert "image" in phase_data.columns
    assert info["manufacturer"] == "siemens"


def test_read_and_process_pandas_missing_phase_folder(logger: Logger, mag_subfolder_settings: dict):
    """Raise when complex data is requested without a phase folder."""
    with pytest.raises(FileNotFoundError):
        read_and_process_pandas(logger, mag_subfolder_settings)


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        # Error when a manufacturer column is absent in saved dataframe
        pytest.param({"some_col": [1, 2, 3]}, "The 'Manufacturer' column is missing", id="missing_column"),
        # Error when dataframe contains no rows
        pytest.param({"Manufacturer": []}, "The data DataFrame is empty", id="empty"),
        # Reject unsupported manufacturer strings
        pytest.param({"Manufacturer": ["unknown"]}, "Manufacturer not supported", id="unsupported"),
    ],
)
def test_read_and_process_pandas_manufacturer_errors(
    logger: Logger,
    basic_settings: dict,
    columns: dict,
    match: str,
):
    """Error when a supported manufacturer cannot be inferred from the dataframe."""
    write_database(basic_settings["dicom_folder"], columns=columns)
    with pytest.raises(ValueError, match=match):
        read_and_process_pandas(logger, basic_settings)
