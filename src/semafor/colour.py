"""Measuring each colony's brightness and deciding its colour.

A colony's colour is log10(cy3 / cy2) measured in a disc at its centre. Across every imaging
session in this project that number is cleanly bimodal: green colonies sit near -1.1 and red
ones near +0.5, so two fixed thresholds separate them and anything between is `ambiguous`.
"""

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

T_GREEN = -0.45   # below this a colony is green
T_RED = 0.0       # above this it is red; between the two it is ambiguous
DISC = 0.7        # the colour is measured inside this share of the colony's radius


def mean_in_discs(images: list[np.ndarray], colonies: pd.DataFrame, fraction: float = 0.7) -> list[np.ndarray]:
    """Mean of each image inside a disc of ``fraction`` × radius around every colony.

    Discs are drawn largest first, so where they overlap the smaller colony keeps its pixels.

    Returns:
        One array per image with one value per colony (in the order of ``colonies``).
    """
    x, y, radius = (colonies[column].to_numpy(dtype=float) for column in ("x", "y", "radius"))
    if len(colonies) == 0:
        return [np.array([]) for _ in images]
    discs = np.zeros(images[0].shape, np.int32)
    for i in np.argsort(-radius):
        cv2.circle(discs, (round(x[i]), round(y[i])), max(1, round(fraction * radius[i])), int(i) + 1, thickness=-1)
    index = np.arange(1, len(colonies) + 1)
    with np.errstate(invalid="ignore"):  # a disc completely covered by smaller ones has no pixels of its own
        return [np.nan_to_num(ndimage.mean(image, discs, index)) for image in images]


def measure(green: np.ndarray, red: np.ndarray, colonies: pd.DataFrame, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Measures the colour and brightness of colonies.

    Args:
        green: Background-free cy2 image.
        red: Background-free cy3 image.
        colonies: Table with the columns ``x``, ``y`` and ``radius``.
        fraction: Part of each radius in which to measure.

    Returns:
        log10(cy3 / cy2) per colony, and the mean brightness of its brighter channel.
    """
    green_signal, red_signal = mean_in_discs([green, red], colonies, fraction)
    return np.log10((red_signal + 1) / (green_signal + 1)), np.maximum(green_signal, red_signal)  # +1: no division by 0


def label_from_ratio(log_ratio: np.ndarray, t_green: float, t_red: float) -> np.ndarray:
    """Returns "green" below ``t_green``, "red" above ``t_red`` and "ambiguous" in between."""
    return np.where(log_ratio < t_green, "green", np.where(log_ratio > t_red, "red", "ambiguous"))


