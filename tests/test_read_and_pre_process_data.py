from logging import Logger
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from indi.extensions.read_data.read_and_pre_process_data import read_and_process_pandas


@pytest.fixture
def basic_settings(tmp_path: Path) -> dict:
    """Set up a temporary diffusion_images folder with minimal settings."""
    dicom_folder = tmp_path / "diffusion_images"
    dicom_folder.mkdir()
    return {"dicom_folder": str(dicom_folder), "complex_data": False}


def create_test_data_gz(
    folder: Path | str,
    info: dict | None = None,
    manufacturer: str = "siemens",
    n: int = 3,
    columns: dict | None = None,
) -> pd.DataFrame:
    """Create a gzipped dataframe resembling diffusion metadata.

    Args:
        folder (Path | str): Destination directory for the pickle file.
        info (dict | None): Optional metadata stored in ``attrs``.
        manufacturer (str): Manufacturer name to inject in the dataframe.
        n (int): Number of rows to generate.
        columns (dict | None): Optional dataframe columns to write instead of defaults.

    Returns:
        pd.DataFrame: Generated dataframe with attached ``info`` metadata.
    """
    if columns is None:
        columns = {"Manufacturer": [manufacturer] * n, "some_col": np.arange(n)}
    df = pd.DataFrame(columns)
    if info is None:
        info = {"Rows": 2, "Columns": 2}
    df.attrs["info"] = info
    save_path = Path(folder) / "data.gz"
    df.to_pickle(save_path)
    return df


def create_test_images_h5(folder: Path | str, n: int = 3, shape: tuple[int, int] = (2, 2)) -> np.ndarray:
    """Create an HDF5 file with dummy image data.

    Args:
        folder (Path | str): Destination directory for the H5 file.
        n (int): Number of images to create.
        shape (tuple[int, int]): Spatial dimensions of each image.

    Returns:
        np.ndarray: Array of generated images.
    """
    images = np.arange(n * shape[0] * shape[1]).reshape(n, *shape)
    save_path = Path(folder) / "images.h5"
    with h5py.File(save_path, "w") as hf:
        hf.create_dataset("pixel_values", data=images)
    return images


def write_database(folder: Path | str, n: int = 3, **kwargs) -> pd.DataFrame:
    """Write a matching ``data.gz`` and ``images.h5`` pair into a folder.

    Args:
        folder (Path | str): Destination directory.
        n (int): Number of rows and images to create.
        **kwargs: Passed through to ``create_test_data_gz``.

    Returns:
        pd.DataFrame: Generated dataframe.
    """
    df = create_test_data_gz(folder, n=n, **kwargs)
    create_test_images_h5(folder, n=len(df))
    return df


@pytest.fixture
def basic_database(basic_settings: dict) -> dict:
    """Write a magnitude-only database and return the settings pointing at it."""
    write_database(basic_settings["dicom_folder"])
    return basic_settings


@pytest.fixture
def magnitude_data_setup(basic_settings: dict) -> dict:
    """Create a ``mag`` subfolder containing a database, without a phase folder."""
    dicom_folder = Path(basic_settings["dicom_folder"])
    mag_folder = dicom_folder / "mag"
    mag_folder.mkdir()
    write_database(mag_folder)
    return {"settings": basic_settings, "mag_folder": mag_folder, "dicom_folder": dicom_folder}


@pytest.fixture
def complex_data_setup(magnitude_data_setup: dict) -> dict:
    """Extend the magnitude setup with a ``phase`` subfolder containing a database."""
    phase_folder = magnitude_data_setup["dicom_folder"] / "phase"
    phase_folder.mkdir()
    write_database(phase_folder)
    return {**magnitude_data_setup, "phase_folder": phase_folder}


def test_read_and_process_pandas_data_shape(logger: Logger, basic_database: dict):
    """Magnitude-only load returns image-bearing data, an empty phase frame and an info dict."""
    data, data_phase, info = read_and_process_pandas(logger, basic_database)

    assert isinstance(data, pd.DataFrame)
    assert data_phase.empty
    assert isinstance(info, dict)
    assert "image" in data.columns
    assert len(data) == 3
    assert all(isinstance(image, np.ndarray) for image in data["image"])


def test_read_and_process_pandas_metadata_passthrough(logger: Logger, basic_database: dict):
    """Metadata stored in the dataframe attrs is returned unchanged."""
    _, _, info = read_and_process_pandas(logger, basic_database)

    assert info["Rows"] == 2
    assert info["Columns"] == 2


def test_read_and_process_pandas_infers_manufacturer(logger: Logger, basic_database: dict):
    """Manufacturer is inferred from the data when absent from the metadata."""
    _, _, info = read_and_process_pandas(logger, basic_database)

    assert info["manufacturer"] == "siemens"


def test_read_and_process_pandas_missing_data_gz(logger: Logger, basic_settings: dict):
    """Ensure missing data.gz raises FileNotFoundError."""
    # No data.gz file
    with pytest.raises(FileNotFoundError):
        read_and_process_pandas(logger, basic_settings)


def test_read_and_process_pandas_missing_images_h5(logger: Logger, basic_settings: dict):
    """Ensure missing images.h5 triggers an OSError."""
    create_test_data_gz(basic_settings["dicom_folder"])
    # No images.h5
    with pytest.raises(OSError):
        read_and_process_pandas(logger, basic_settings)


def test_read_and_process_pandas_complex_data_sets_flag(logger: Logger, complex_data_setup: dict):
    """Finding mag and phase folders switches ``complex_data`` on in the settings."""
    settings = complex_data_setup["settings"]

    read_and_process_pandas(logger, settings)

    assert settings["complex_data"] is True


def test_read_and_process_pandas_complex_data_returns_data(logger: Logger, complex_data_setup: dict):
    """Complex load returns magnitude and phase dataframes with images and the inferred manufacturer."""
    data, phase_data, info = read_and_process_pandas(logger, complex_data_setup["settings"])

    assert isinstance(data, pd.DataFrame)
    assert isinstance(phase_data, pd.DataFrame)
    assert "image" in data.columns
    assert "image" in phase_data.columns
    assert info["manufacturer"] == "siemens"


def test_read_and_process_pandas_missing_phase_folder(logger: Logger, magnitude_data_setup: dict):
    """Raise when complex data is requested without a phase folder."""
    with pytest.raises(FileNotFoundError):
        read_and_process_pandas(logger, magnitude_data_setup["settings"])


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        # Error when a manufacturer column is absent in saved dataframe
        pytest.param({"some_col": [1, 2, 3]}, "The 'Manufacturer' column is missing"),
        # Error when dataframe contains no rows
        pytest.param({"Manufacturer": []}, "The data DataFrame is empty"),
        # Reject unsupported manufacturer strings
        pytest.param({"Manufacturer": ["unknown"]}, "Manufacturer not supported"),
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
