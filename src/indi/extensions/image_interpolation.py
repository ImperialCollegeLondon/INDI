import logging

import numpy as np
import pandas as pd
from scipy.signal import resample


def image_interpolation(
    data: pd.DataFrame,
    logger: logging.Logger,
    settings: dict,
    info: dict,
    ref_images: dict,
    mask_3c: np.ndarray,
    average_images: dict,
    segmentation,
) -> tuple[pd.DataFrame, dict, dict, np.ndarray, np.ndarray, dict]:
    """
    Interpolates the images in the data dataframe by the factor specified in settings["img_interp_factor"].
    Also updates the reference images, mask, and average images accordingly.

    Args:
        data (pd.DataFrame): DataFrame containing image data.
        logger (logging.Logger): Logger for debug messages.
        settings (dict): Dictionary containing processing settings.
        info (dict): Dictionary containing image metadata.
        ref_images (dict): Reference images for registration.
        mask_3c (np.ndarray): Mask for the 3-channel image.
        average_images (np.ndarray): Average images for each slice.
        segmentation (dict): Segmentation mask for the images.

    Returns:
        pd.DataFrame: Updated data dataframe with interpolated images.
        dict: Updated info dictionary with new image size and pixel spacing.
        dict: Updated reference images dictionary with interpolated images.
        np.ndarray: Updated mask for the 3-channel image.
        np.ndarray: Updated average images array with interpolated images.
        dict: Updated segmentation mask for the images.
    """

    logger.debug("Interpolating images by a factor of %d", settings["img_interp_factor"])
    logger.debug("Image size before interpolation: %dx%d", info["Rows"], info["Columns"])

    factor = settings["img_interp_factor"]

    def interpolate(img):
        for axis in (0, 1):
            img = resample(
                img,
                img.shape[axis] * factor,
                axis=axis,
                window=("tukey", 0.4),
            )
        return img.astype(np.float64)

    data["image"] = data["image"].apply(interpolate)

    # update the info dictionary to reflect the new image size
    info["Rows"] *= factor
    info["Columns"] *= factor
    info["img_size"] = [
        info["img_size"][0] * factor,
        info["img_size"][1] * factor,
    ]
    info["pixel_spacing"] = [
        info["pixel_spacing"][0] / factor,
        info["pixel_spacing"][1] / factor,
    ]
    logger.debug("Image size after interpolation: %dx%d", info["Rows"], info["Columns"])

    # interpolate reference images
    for slice_str in ref_images:
        ref_images[slice_str]["image"] = interpolate(ref_images[slice_str]["image"])

    # interpolate mask
    mask_3c = np.repeat(np.repeat(mask_3c, factor, axis=1), factor, axis=2)

    # interpolate average images
    new_average_images = []
    for idx, average_image in enumerate(average_images):
        new_average_images.append(interpolate(average_image))
    average_images = np.array(new_average_images)

    # change the positions of the segmentation points to match the interpolated image size
    for slice_idx in segmentation:
        for key in segmentation[slice_idx]:
            if isinstance(segmentation[slice_idx][key], np.ndarray):
                segmentation[slice_idx][key] = segmentation[slice_idx][key] * factor

    return data, info, ref_images, mask_3c, average_images, segmentation
