"""Reading a plate into the form the detector works on.

Four things happen here, in this order:

1. The dish is found, so that the glowing wall and anything outside it are ignored.
2. The agar's own glow is estimated from the pixels that are not colonies, and subtracted.
3. The light each channel leaks into the other is measured, as a curve rather than a constant
   fraction, because on these exports it is not one, and subtracted.
4. Saturated pixels are marked. Their true brightness is unknown, only "at least this", so the
   detector treats them as a lower bound rather than as a value.

The result is :class:`Prepared`: one background-free, unmixed image per colour.
"""

import os
from dataclasses import dataclass

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # must precede numpy; see internal.md
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from skimage.measure import CircleModel, ransac

from semafor.plates import Plate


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




SATURATED = 254
COMPRESSED = 230        # above this the export squashes brightness: the true value is at least what is seen
GROUP_LEVEL = 6.0       # only for the free-agar share in prepare()
MIN_SHARE_OF_TYPICAL = 0.3   # a colony must reach this share of the plate's typical colony height
MIN_HEIGHT = 20.0       # ... and at least this many counts above background
VISIBLE = 0.25          # a colony's visible edge: where its dome has fallen to 25 % of its height
DIP = 0.1               # two colonies are never merged if the image dips >= 10 % between them
REMNANT = 0.5           # in the other channel, a colony fainter than this share is leftover leak
SEED_H = 3.0            # a peak must stand this far (counts) above its saddle to start a colony
ADD_SHARE = 0.3         # a residual bump of this share of the floor is tried as a new colony
TRY_VISIBLE = 0.15      # ... if it makes up this share of the brightness there (checked properly after refit)
WIDTH_RANGE = (0.5, 1.6)  # allowed widths, as multiples of the plate's typical width
REL_ERROR = 0.06        # expected model error, as a share of local brightness
ADD_Z = 4.0             # residual bump (in expected errors) that triggers adding a colony
SHARE_MIN = 0.4         # a colony must give >= this share of the brightness at its own centre
MERGE_DISTANCE = 1.5    # pairs closer than this many widths are tested for being one colony
MERGE_RATIO = 1.2       # ... and merged if one dome's chi^2 is at most this times two domes' chi^2


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


# ---------------------------------------------------------------------------------------------
# 1. Preparation
# ---------------------------------------------------------------------------------------------
def background(image: np.ndarray, dish: np.ndarray, sigma: float = 25, rounds: int = 3) -> tuple[np.ndarray, float]:
    """Smooth background from non-colony pixels (normalised convolution); also a noise level."""
    use = dish.copy()
    for _ in range(rounds):
        level = blur(image * use, sigma) / np.maximum(blur(use.astype(np.float32), sigma), 1e-3)
        rest = image - level
        values = rest[use]
        noise = max(1.4826 * float(np.median(np.abs(values - np.median(values)))), 0.5)
        colonies = cv2.dilate((rest > max(3 * noise, 4)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        use = dish & ~colonies
        if use.sum() < 0.05 * dish.sum():   # almost no free agar: keep the previous estimate
            break
    return level, noise


def leak_curve(source: np.ndarray, target: np.ndarray, usable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Brightness in ``target`` caused by ``source`` light, as a function of source brightness.

    In bins of source brightness, among pixels where the source clearly dominates, the 25th
    percentile of target/source (biased low on purpose: under-subtraction leaves a faint
    remnant that the final merge removes, over-subtraction would eat real colonies).
    """
    edges = np.array([8, 20, 35, 55, 80, 110, 145, 185, 230, 256])
    xs, ys = [0.0], [0.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        pick = usable & (source >= lo) & (source < hi) & (target < 0.7 * source)
        if pick.sum() >= 150:
            centre = float(np.median(source[pick]))
            xs.append(centre)
            ys.append(max(0.0, float(np.percentile(target[pick] / source[pick], 25))) * centre)
    if len(xs) < 3:
        return np.array([0.0, 255.0]), np.array([0.0, 0.05 * 255])
    ys = np.maximum.accumulate(ys)
    xs.append(400.0)
    ys = np.append(ys, ys[-1] / xs[-2] * 400.0)   # beyond the data: constant ratio
    return np.array(xs), ys


@dataclass
class Prepared:
    name: str
    raw: dict                 # colour -> raw image
    signal: dict              # colour -> unmixed, background-free signal
    saturated: np.ndarray     # either raw channel saturated
    dish: np.ndarray
    leak: dict                # "green->red" / "red->green" -> (xs, ys)
    free_agar: float          # share of the dish not covered by colonies


def prepare(plate: Plate, margin: float = 0.01) -> Prepared:
    dish = wall_mask(plate.green.shape, dish_circle(plate), margin)
    bg_green, _ = background(plate.green, dish)
    bg_red, _ = background(plate.red, dish)
    green, red = plate.green - bg_green, plate.red - bg_red
    saturated = (plate.green >= SATURATED) | (plate.red >= SATURATED)
    usable = dish & ~(cv2.dilate(saturated.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    g2r = leak_curve(blur(green, 1), blur(red, 1), usable)
    r2g = leak_curve(blur(red, 1), blur(green, 1), usable)
    pos = lambda a: np.clip(a, 0, None)
    red1 = red - np.interp(pos(green), *g2r)
    green1 = green - np.interp(pos(red), *r2g)
    red2 = red - np.interp(pos(green1), *g2r)          # one fixed-point step for mixed pixels
    green2 = green - np.interp(pos(red1), *r2g)
    free = float((((blur(green, 1) < GROUP_LEVEL) & (blur(red, 1) < GROUP_LEVEL))[dish]).mean())
    return Prepared(plate.name, {"green": plate.green, "red": plate.red},
                    {"green": (green2 * dish).astype(np.float32), "red": (red2 * dish).astype(np.float32)},
                    saturated, dish, {"green->red": g2r, "red->green": r2g}, free)


# ---------------------------------------------------------------------------------------------
# 2. Groups
# ---------------------------------------------------------------------------------------------
