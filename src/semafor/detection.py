"""Finding colonies on a plate and deciding whether each one is green, red or ambiguous.

The algorithm has four steps, which the app runs separately:

1. **Background removal.** The agar glows unevenly. A white top-hat filter (the image minus
   its morphological opening with a disc larger than any colony) keeps only small bright
   objects, i.e. the colonies.
2. **Plate mask.** The inner wall of the dish is found as a circle. Detections outside it,
   or in a thin band along it (mostly reflections), are ignored.
3. **Detection.** Every colony is bright in at least one channel, so colonies are searched
   for in the pixel-wise maximum of both background-free channels with :func:`find_log`
   (Laplacian-of-Gaussian blobs) or :func:`find_foreground` (distance transform and watershed
   on the bright foreground), or in each channel separately with :func:`find_channel_peaks`
   (local maxima of a sharpened image).
4. **Classification.** In both channels, the mean background-free brightness inside part of
   each colony's radius is measured. The ratio log10(cy3 / cy2) does not depend on colony
   size or overall brightness, only on the colony's colour. Two thresholds turn it into a
   label (:func:`label_from_ratio`).
"""

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from skimage.feature import blob_log
from skimage.measure import CircleModel, ransac
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from semafor.plates import Plate


@dataclass(frozen=True)
class Params:
    """Settings of :func:`detect`, the one-step pipeline used by the scripts.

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


@dataclass
class LogSettings:
    """Settings of the LoG detection method; see :func:`find_log`."""

    threshold: float = 11.0
    min_radius: float = 2.0
    max_radius: float = 8.0
    overlap: float = 0.5
    num_sigma: int = 10


@dataclass
class ForegroundSettings:
    """Settings of the foreground detection method; see :func:`find_foreground`."""

    min_brightness: float = 15.0
    local_contrast: float = 0.65
    split: float = 0.4
    local_window: int = 15
    min_area: int = 12


@dataclass
class PeakSettings:
    """Settings of the peaks detection method; see :func:`find_channel_peaks`."""

    colony_size: float = 1.0
    separation: float = 0.1
    threshold: float = 11.0
    min_distance: float = 4.0
    bleed_through: float = 0.35


@dataclass
class Settings:
    """All settings of the app's algorithm for one plate.

    Attributes:
        shift: (dx, dy) shift between cy2 and cy3, in pixels. None until the plate is opened.
        wall: Centre x, centre y and radius of the dish wall. None until the plate is opened.
        background_size: Diameter (px) of the disc used to estimate the agar background.
        plate_margin: Ignored band along the wall, as a fraction of its radius.
        min_signal: Algorithm's circles fainter than this are hidden (0-255 grey levels).
        method: Detection method, ``"log"``, ``"foreground"`` or ``"peaks"``.
        log: Settings of the LoG method.
        foreground: Settings of the foreground method.
        peaks: Settings of the peaks method.
        t_green: Colonies with a log-ratio below this are green.
        t_red: Colonies with a log-ratio above this are red.
        disc_fraction: Part of the radius in which the colour is measured.
    """

    shift: tuple[float, float] | None = None
    wall: tuple[float, float, float] | None = None
    background_size: int = 41
    plate_margin: float = 0.01
    min_signal: float = 0.0
    method: str = "log"
    log: LogSettings = field(default_factory=LogSettings)
    foreground: ForegroundSettings = field(default_factory=ForegroundSettings)
    peaks: PeakSettings = field(default_factory=PeakSettings)
    t_green: float = -0.45
    t_red: float = 0.0
    disc_fraction: float = 0.7

    def to_dict(self) -> dict:
        """Returns the settings as a dictionary that can be saved as JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "Settings":
        """Makes settings from :meth:`to_dict` output; missing values get their defaults."""
        values = dict(values)
        log = LogSettings(**values.pop("log", {}))
        foreground = ForegroundSettings(**values.pop("foreground", {}))
        peaks = PeakSettings(**values.pop("peaks", {}))
        settings = cls(log=log, foreground=foreground, peaks=peaks, **values)
        settings.shift = tuple(settings.shift) if settings.shift is not None else None
        settings.wall = tuple(settings.wall) if settings.wall is not None else None
        return settings


class PlateImages:
    """The images of one plate, with the background-free versions computed when needed."""

    def __init__(self, plate: Plate) -> None:
        self.plate = plate
        self._size: int | None = None
        self._clean: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def clean(self, background_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns background-free cy2, background-free cy3 and the detection image."""
        if background_size != self._size:
            green = remove_background(self.plate.green, background_size)
            red = remove_background(self.plate.red, background_size)
            self._size, self._clean = background_size, (green, red, np.maximum(green, red))
        return self._clean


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


def wall_mask(shape: tuple[int, int], wall: tuple[float, float, float], margin: float = 0.0) -> np.ndarray:
    """Returns a boolean mask that is True inside the wall, except for a band along it.

    Args:
        shape: Height and width of the image.
        wall: Centre x, centre y and radius of the wall.
        margin: Width of the excluded band (mostly reflections), as a fraction of the radius.
    """
    cx, cy, radius = wall
    rows, cols = np.indices(shape)
    return np.hypot(cols - cx, rows - cy) < (1 - margin) * radius


def plate_mask(plate: Plate, margin: float = 0.0) -> np.ndarray:
    """Returns the :func:`wall_mask` of a plate, fitting its wall first."""
    return wall_mask(plate.green.shape, dish_circle(plate), margin)


def coverage(detection_image: np.ndarray, mask: np.ndarray, level: float = 15.0) -> float:
    """Returns the share of the dish that is bright: a rough hint that a plate is crowded."""
    return float((detection_image[mask] > level).mean()) if mask.any() else 0.0


def find_log(image: np.ndarray, mask: np.ndarray, settings: LogSettings) -> pd.DataFrame:
    """Finds colonies as Laplacian-of-Gaussian blobs (:func:`skimage.feature.blob_log`).

    Args:
        image: The detection image.
        mask: True where a circle's centre is allowed.
        settings: The method's settings.

    Returns:
        Table with the columns ``x``, ``y`` and ``radius``.
    """
    blobs = blob_log(
        image,
        min_sigma=settings.min_radius / np.sqrt(2),  # a disc of radius r responds most at sigma = r / sqrt(2)
        max_sigma=max(settings.max_radius, settings.min_radius) / np.sqrt(2),
        num_sigma=int(settings.num_sigma),
        threshold=settings.threshold,
        overlap=settings.overlap,
        exclude_border=False,
    )
    y, x = blobs[:, 0], blobs[:, 1]
    colonies = pd.DataFrame({"x": x, "y": y, "radius": blobs[:, 2] * np.sqrt(2)})
    return colonies[mask[y.astype(int), x.astype(int)]].reset_index(drop=True)


def find_foreground(image: np.ndarray, mask: np.ndarray, settings: ForegroundSettings) -> pd.DataFrame:
    """Finds colonies by splitting the bright foreground into roughly round regions.

    1. A pixel is foreground if it is brighter than ``min_brightness`` and brighter than
       ``local_contrast`` × the brightest pixel within ``local_window``.
    2. The distance transform of the foreground (each pixel's distance to the background)
       has one peak per round part. It is equivalent to eroding at every size at once.
    3. Peaks standing at least ``split`` above their surroundings seed a watershed, which
       gives one region per colony. Regions smaller than ``min_area`` are ignored.

    Args:
        image: The detection image.
        mask: True where foreground is allowed.
        settings: The method's settings.

    Returns:
        Table with the columns ``x``, ``y`` and ``radius``. The radius is that of a circle
        with the region's area, so it is not limited.
    """
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(settings.local_window), int(settings.local_window)))
    foreground = (image > settings.min_brightness) & (image > settings.local_contrast * cv2.dilate(image, disc)) & mask
    foreground = ndimage.binary_fill_holes(foreground)
    distance = cv2.distanceTransform(foreground.astype(np.uint8), cv2.DIST_L2, 5)
    seeds, _ = ndimage.label(h_maxima(distance, max(settings.split, 0.05)), structure=np.ones((3, 3)))
    regions = watershed(-distance, seeds, mask=foreground).ravel()
    rows, cols = np.indices(image.shape)
    area = np.bincount(regions)[1:]
    keep = area >= settings.min_area
    return pd.DataFrame({
        "x": (np.bincount(regions, cols.ravel())[1:][keep] / area[keep]),
        "y": (np.bincount(regions, rows.ravel())[1:][keep] / area[keep]),
        "radius": np.sqrt(area[keep] / np.pi),
    })


def _strongest_apart(points: np.ndarray, strength: np.ndarray, distance: float) -> np.ndarray:
    """Returns the indices of points that remain when each one removes its weaker close neighbours."""
    tree = cKDTree(points)
    removed = np.zeros(len(points), bool)
    kept = []
    for index in np.argsort(-strength):
        if not removed[index]:
            kept.append(index)
            removed[tree.query_ball_point(points[index], distance)] = True
    return np.sort(np.array(kept, dtype=int))


def find_channel_peaks(green: np.ndarray, red: np.ndarray, mask: np.ndarray, settings: PeakSettings) -> pd.DataFrame:
    """Finds colonies as local maxima of each sharpened channel. Colony size is not measured.

    1. Each channel is sharpened with a difference of Gaussians, which deepens the dips between
       touching colonies. A colony next to a much brighter one of the other colour keeps its own
       peak, because each channel is searched separately.
    2. A maximum counts if it stands at least ``separation`` above the saddle to a higher
       neighbour. This is measured on the log of the image, so the same relative dip counts in
       faint and in bright colonies. It must also reach ``threshold``.
    3. A peak is dropped if its channel is below ``bleed_through`` × the other channel there,
       since it is then only the other colour leaking through.
    4. Of peaks closer than ``min_distance``, only the strongest stays.

    Args:
        green: Background-free cy2 image.
        red: Background-free cy3 image.
        mask: True where a circle's centre is allowed.
        settings: The method's settings.

    Returns:
        Table with the columns ``x``, ``y`` and ``radius``. The radius is a fixed value derived
        from ``colony_size``, used only for drawing and for measuring the colour.
    """
    size = settings.colony_size
    smooth_green, smooth_red = (cv2.GaussianBlur(channel, (0, 0), 1) for channel in (green, red))
    points, strengths = [], []
    for channel, own, other in ((green, smooth_green, smooth_red), (red, smooth_red, smooth_green)):
        sharp = cv2.GaussianBlur(channel, (0, 0), size) - cv2.GaussianBlur(channel, (0, 0), 2.5 * size)
        maxima = h_maxima(np.log1p(np.clip(sharp, 0, None)), max(settings.separation, 0.01))
        regions, count = ndimage.label(maxima, structure=np.ones((3, 3)))
        centres = np.array(ndimage.center_of_mass(maxima, regions, np.arange(1, count + 1))).reshape(-1, 2)
        rows, cols = centres.round().astype(int).T
        keep = (sharp[rows, cols] > settings.threshold) & (own[rows, cols] > settings.bleed_through * other[rows, cols]) & mask[rows, cols]
        points.append(centres[keep])
        strengths.append(own[rows, cols][keep])
    points, strengths = np.vstack(points), np.concatenate(strengths)
    if len(points) == 0:
        return pd.DataFrame({"x": [], "y": [], "radius": []})
    points = points[_strongest_apart(points, strengths, settings.min_distance)]
    return pd.DataFrame({"x": points[:, 1], "y": points[:, 0], "radius": max(3.0, 2 * size)})


def snap_circle(image: np.ndarray, x: float, y: float, radius: float, search: int = 4) -> tuple[float, float, float]:
    """Moves a clicked point onto the nearest colony and estimates that colony's radius.

    The brightest pixel near the click is taken as the colony. Rays are then sent out in 16
    directions until the brightness falls below half of the peak. The median ray length is
    the radius, so a touching neighbour in some directions does not matter.

    Args:
        image: The detection image.
        x: Clicked x.
        y: Clicked y.
        radius: Radius to use if there is no clear colony at the click.
        search: How far from the click the peak may be, in pixels.

    Returns:
        Centre x, centre y and radius of the new circle.
    """
    height, width = image.shape
    left, top = max(0, round(x) - search), max(0, round(y) - search)
    window = image[top:round(y) + search + 1, left:round(x) + search + 1]
    if window.size == 0 or window.max() < 8:  # 8 grey levels above background: not a clear colony
        return x, y, radius
    row, col = np.unravel_index(np.argmax(window), window.shape)
    level = window[row, col] / 2
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    steps = np.arange(0, 40, 0.5)

    def ray_lengths(cx: float, cy: float) -> np.ndarray:
        columns = np.clip(np.round(cx + np.outer(np.cos(angles), steps)).astype(int), 0, width - 1)
        rows = np.clip(np.round(cy + np.outer(np.sin(angles), steps)).astype(int), 0, height - 1)
        return steps[np.argmax(image[rows, columns] < level, axis=1)]

    cx, cy = col + left, row + top
    lengths = ray_lengths(cx, cy)  # re-centre once: on a flat colony the brightest pixel can be anywhere
    cx, cy = cx + np.mean(lengths * np.cos(angles)), cy + np.mean(lengths * np.sin(angles))
    return float(cx), float(cy), float(max(np.median(ray_lengths(cx, cy)), 1.5))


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


def detect(plate: Plate, params: Params = Params()) -> pd.DataFrame:
    """Finds and classifies all colonies in one go (used by the tuning scripts, not the app).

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
    settings = LogSettings(params.threshold, params.min_radius, params.max_radius, params.overlap)
    colonies = find_log(np.maximum(green, red), plate_mask(plate, params.plate_margin), settings)
    colonies["log_ratio"], _ = measure(green, red, colonies, 0.7)
    colonies.insert(3, "label", np.where(colonies["log_ratio"] > params.red_threshold, "red", "green"))
    return colonies
