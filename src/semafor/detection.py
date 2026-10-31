"""Finding colonies on a plate and deciding whether each one is green or red.

The algorithm has four steps:

1. **Background removal.** The agar glows unevenly. A white top-hat filter (the image minus
   its morphological opening with a disc larger than any colony) keeps only small bright
   objects, i.e. the colonies.
2. **Plate mask.** The inner wall of the dish is found as a circle. Detections outside it,
   or in a thin band along it (mostly reflections), are ignored.
3. **Detection.** Every colony is bright in at least one channel, so colonies are searched
   for in the pixel-wise maximum of both background-free channels. The Laplacian-of-Gaussian
   blob detector (:func:`skimage.feature.blob_log`) returns a centre and radius per colony.
4. **Classification.** In both channels, the mean background-free brightness inside 70 % of
   each colony's radius is measured. Colonies with log10(cy3 / cy2) above
   ``Params.red_threshold`` are labelled red, the rest green. The ratio does not depend on
   colony size or overall brightness, only on the colony's colour.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.signal import find_peaks
from skimage.feature import blob_log
from skimage.measure import CircleModel, ransac

from semafor.plates import Plate


@dataclass(frozen=True)
class Params:
    """Settings of the colony detector.

    Attributes:
        min_radius: Smallest colony radius searched for, in pixels.
        max_radius: Largest colony radius searched for, in pixels. Too large a value makes
            the detector put one big circle around a cluster of small colonies.
        threshold: Minimum blob strength (roughly the brightness above background, in 0-255
            grey levels, that a colony needs). Lower finds fainter colonies but also more
            false ones.
        red_threshold: Colonies with log10(cy3 / cy2) above this are red, below it green.
        overlap: Two detections overlapping by more than this fraction of their area are
            merged into one.
        background_size: Diameter (px) of the disc used to estimate the agar background.
            Must be clearly larger than the largest colony.
        plate_margin: Width of the band along the inner wall of the dish that is ignored,
            as a fraction of the wall radius.

    The defaults were tuned with ``scripts/gridsearch.py`` on 17 checked plates from all 8
    imaging sessions (2026-10-31); see ALGORITHM.md.
    """

    min_radius: float = 2.0
    max_radius: float = 8.0
    threshold: float = 11.0
    red_threshold: float = -0.15
    overlap: float = 0.5
    background_size: int = 41
    plate_margin: float = 0.01


def remove_background(image: np.ndarray, size: int) -> np.ndarray:
    """Removes slowly varying background (white top-hat after light denoising)."""
    smooth = cv2.GaussianBlur(image, (0, 0), 1)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, disc)


def dish_circle(plate: Plate) -> tuple[float, float, float]:
    """Finds the inner wall of the dish, i.e. the edge of the agar.

    1. The whole dish (including its plastic rim) is the largest bright region of the heavily
       blurred log-image (Otsu threshold). It gives a rough centre and radius.
    2. The dish edge shows up as thin bright concentric rings a little inside that radius:
       the inner wall, and on some plates also the outer rim. Along 360 rays from the rough
       centre, every clear brightness peak is a candidate ring point. Colonies near the wall
       produce peaks too, but only rings produce peaks that lie on one circle at many angles.
    3. Circles are fitted to the candidate points with RANSAC, which ignores the colony peaks,
       one after another (the points of each found ring are removed before the next fit).
       Rings must have points at >= 30 % of the angles and share the centre of the
       best-supported ring. The innermost of them is the inner wall.

    Returns:
        Centre x, centre y and radius of the inner wall, in pixels.
    """
    blurred = cv2.GaussianBlur(np.log1p(plate.green + plate.red), (0, 0), 8)
    blurred = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bright = cv2.threshold(blurred, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, regions, stats, _ = cv2.connectedComponentsWithStats(bright)
    dish = ndimage.binary_fill_holes(regions == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    rows, cols = np.nonzero(dish)
    cx, cy, rough = cols.mean(), rows.mean(), np.sqrt(dish.sum() / np.pi)

    image = cv2.GaussianBlur(np.log1p(np.maximum(plate.green, plate.red)), (0, 0), 1.5)
    radii = np.arange(0.85 * rough, rough, 0.5)
    points, angles = [], []
    for k, angle in enumerate(np.linspace(0, 2 * np.pi, 360, endpoint=False)):
        x, y = (cx + radii * np.cos(angle)).astype(np.float32), (cy + radii * np.sin(angle)).astype(np.float32)
        profile = cv2.remap(image, x[None], y[None], cv2.INTER_LINEAR)[0]
        peaks, _ = find_peaks(profile, prominence=0.15)  # in log units: at least ~16 % brighter than around it
        points.extend(zip(x[peaks], y[peaks]))
        angles.extend([k] * len(peaks))
    points, angles = np.array(points), np.array(angles)

    rings = []  # (support, x, y, radius)
    for _ in range(4):
        if len(points) < 3:
            break
        model, inliers = ransac(points, CircleModel, min_samples=3, residual_threshold=2, max_trials=3000, rng=0,
                                is_model_valid=lambda m, *_: 0.86 * rough < m.radius < rough)
        if model is None:
            break
        support = len(np.unique(angles[inliers])) / 360
        if support < 0.3:
            break
        rings.append((support, *model.center, model.radius))
        points, angles = points[~inliers], angles[~inliers]
    if not rings:  # no ring found: fall back to the typical wall position
        return cx, cy, 0.93 * rough
    _, bx, by, _ = max(rings)
    concentric = [ring for ring in rings if np.hypot(ring[1] - bx, ring[2] - by) < 10]
    _, x, y, radius = min(concentric, key=lambda ring: ring[3])
    return x, y, radius


def plate_mask(plate: Plate, margin: float = 0.0) -> np.ndarray:
    """Returns a boolean mask that is True on the agar, inside the inner wall of the dish.

    A band of width ``margin`` × (wall radius) along the wall is excluded as well, which
    removes reflections on the wall.
    """
    cx, cy, radius = dish_circle(plate)
    rows, cols = np.indices(plate.green.shape)
    return np.hypot(cols - cx, rows - cy) < (1 - margin) * radius


def mean_in_discs(images: list[np.ndarray], colonies: pd.DataFrame, fraction: float = 0.7) -> list[np.ndarray]:
    """Mean of each image inside a disc of ``fraction`` × radius around every colony.

    Discs are drawn largest first, so where they overlap the smaller colony keeps its pixels.

    Returns:
        One array per image with one value per colony (in the order of ``colonies``).
    """
    discs = np.zeros(images[0].shape, np.int32)
    for i in np.argsort(-colonies["radius"].to_numpy()):
        x, y, r = colonies.iloc[i][["x", "y", "radius"]]
        cv2.circle(discs, (round(x), round(y)), max(1, round(fraction * r)), int(i) + 1, thickness=-1)
    index = np.arange(1, len(colonies) + 1)
    return [np.asarray(ndimage.mean(image, discs, index)) for image in images]


def detect(plate: Plate, params: Params = Params()) -> pd.DataFrame:
    """Finds and classifies all colonies on a plate.

    Args:
        plate: The aligned plate image.
        params: Detector settings. The defaults were tuned on checked plates with
            ``scripts/gridsearch.py``.

    Returns:
        Table with one row per colony and columns ``x``, ``y``, ``radius`` (pixels),
        ``label`` (``"green"`` or ``"red"``) and ``log_ratio`` (log10 of cy3 / cy2
        brightness, the number the label is based on).
    """
    green = remove_background(plate.green, params.background_size)
    red = remove_background(plate.red, params.background_size)
    blobs = blob_log(
        np.maximum(green, red),
        min_sigma=params.min_radius / np.sqrt(2),  # a disc of radius r responds most at sigma = r / sqrt(2)
        max_sigma=params.max_radius / np.sqrt(2),
        num_sigma=10,
        threshold=params.threshold,
        overlap=params.overlap,
        exclude_border=False,
    )
    y, x = blobs[:, 0], blobs[:, 1]
    colonies = pd.DataFrame({"x": x, "y": y, "radius": blobs[:, 2] * np.sqrt(2)})
    inside = plate_mask(plate, params.plate_margin)[y.astype(int), x.astype(int)]
    colonies = colonies[inside].reset_index(drop=True)

    green_signal, red_signal = mean_in_discs([green, red], colonies)
    colonies["log_ratio"] = np.log10((red_signal + 1) / (green_signal + 1))  # +1 avoids division by zero
    colonies.insert(3, "label", np.where(colonies["log_ratio"] > params.red_threshold, "red", "green"))
    return colonies
