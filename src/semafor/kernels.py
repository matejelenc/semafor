"""Per-plate preparation and a colony kernel measured from the plate itself.

The sparse-recovery methods in this folder all need the same three things from a plate:

1. background-free, leak-corrected signal per colour (reused from ``prepare``,
   whose nonlinear per-plate leak curve already works -- see BRIEF.md);
2. a **kernel**, i.e. the shape of one colony, measured as the median radial profile of
   isolated unsaturated colonies on that plate (an empirical PSF, as in DAOPHOT). The colony
   profile is not Gaussian, so nothing is assumed about its form;
3. a per-pixel noise level, so that the detection threshold can be stated in sigmas instead
   of in grey levels.
"""


from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from semafor.prepare import (COMPRESSED, MIN_HEIGHT, MIN_SHARE_OF_TYPICAL, REL_ERROR,
                             Prepared, blur, prepare)
from semafor.stats import VISIBLE, half_radii, plate_priors, visible_radius

# --- constants, with the evidence for each in FINDINGS.md ---------------------------------
PROFILE_FLOOR = 0.06    # the kernel is truncated where the profile falls below this
RAYS = 24               # rays per colony when measuring the radial profile
ISOLATION = 2.6         # a colony is "isolated" if no brighter peak is within this x its radius
MIN_PEAKS = 12          # below this many isolated colonies the parametric fallback is used
MIN_MEASURED = 4        # below this many clear colonies a width cannot be measured at all
WIDTH_QUANTILE = 0.25   # the colony width is this quantile of the measured radii, not the median
WIDTH_BAND = (0.75, 1.35)   # only colonies this close to that width are stacked into the kernel
REL_ERROR = REL_ERROR   # 0.06: model error as a share of the local brightness
FALLBACK_K = 2.4        # dome exponent used only when the profile cannot be measured
MIN_HEIGHT = MIN_HEIGHT               # 20: faintest colony accepted outright
MIN_SHARE = MIN_SHARE_OF_TYPICAL      # 0.3: ... or this share of the plate's typical
FALLBACK_WIDTH = 4.0    # colony width used only when too few colonies can be measured


@dataclass
class Scale:
    """How big and how bright a colony typically is on one plate and colour."""

    width: float        # s of the dome that matches the typical colony
    typical: float      # typical colony height above its local floor
    floor: float        # faintest colony the method will look for, in counts
    peaks: int          # how many colonies the estimate rests on

    @property
    def radius(self) -> float:
        """Visible radius: where the typical colony has fallen to 25 % of its height."""
        return visible_radius(self.width, FALLBACK_K)


def _local_peaks(smooth: np.ndarray, prep: Prepared, floor: float, window: int):
    """Local maxima of ``smooth`` inside the dish: the brightest point within ``window`` px.

    This replaces ``h_maxima``, which spends most of a plate's run time sorting 1.2 million
    pixels. A plain local maximum over a window of about half a colony gives one peak per
    colony, and the brightness floor keeps agar noise out.
    """
    inner = cv2.erode(prep.dish.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    size = max(3, 2 * int(window) + 1)
    peaks = (smooth >= ndimage.maximum_filter(smooth, size=size)) & inner & (smooth > floor)
    labels, count = ndimage.label(peaks, structure=np.ones((3, 3)))
    if count == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    index = np.arange(1, count + 1)
    centres = np.array(ndimage.maximum_position(smooth, labels, index)).reshape(-1, 2)
    return centres, smooth[centres[:, 0], centres[:, 1]]


def plate_scale(prep: Prepared, colour: str, radius: float | None = None) -> Scale:
    """Typical colony size and brightness of one colour on one plate.

    Same idea as ``plate_priors`` -- the half-brightness radius of clear peaks, and
    the median height above the local glow -- but without ``h_maxima``.
    """
    smooth = blur(prep.signal[colour], 1)
    centres, heights = _local_peaks(smooth, prep, MIN_HEIGHT, 2)
    clear = ~(cv2.dilate(prep.saturated.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if len(centres):
        pick = clear[centres[:, 0], centres[:, 1]]
        centres, heights = centres[pick], heights[pick]
    if len(centres) < MIN_MEASURED:
        return Scale(radius / np.log(1 / VISIBLE) ** (1 / FALLBACK_K) if radius else FALLBACK_WIDTH,
                     4 * MIN_HEIGHT, MIN_HEIGHT, 0)
    radii, floors = half_radii(smooth, centres, heights)
    above = heights - floors
    typical = float(np.median(above))
    floor_counts = max(MIN_HEIGHT, MIN_SHARE * typical)
    if radius is not None:
        return Scale(radius / np.log(1 / VISIBLE) ** (1 / FALLBACK_K), typical, floor_counts, 0)
    good = radii[np.isfinite(radii) & (above >= floor_counts)]
    # A low quantile, not the median: two colonies grown together look like one wide colony,
    # never like one narrow colony, so blends only ever push this estimate up. The median is
    # badly wrong on a plate where almost nothing is separate; the lower quartile is not.
    width = (float(np.quantile(good, WIDTH_QUANTILE)) / np.log(2) ** (1 / FALLBACK_K)
             if len(good) >= MIN_MEASURED else FALLBACK_WIDTH)
    return Scale(width, typical, floor_counts, len(good))


VISIBLE = VISIBLE   # 0.25: where a colony's visible edge is taken to be


@dataclass
class Kernel:
    """One colony's shape on one plate, as a radial profile."""

    radius: np.ndarray      # sample radii in px, starting at 0
    profile: np.ndarray     # profile value, 1.0 at the centre, decreasing to PROFILE_FLOOR
    width: float            # s of the best-fitting A*exp(-(r/s)^k), for reporting and scaling
    exponent: float         # k of the same fit
    peaks: int              # how many isolated colonies it was measured from
    source: str             # "measured" or "parametric"

    @property
    def reach(self) -> float:
        """Radius beyond which the profile is taken as zero."""
        return float(self.radius[-1])

    def render(self, shape: tuple[int, int], x: float, y: float, scale: float = 1.0) -> np.ndarray:
        """The kernel of unit height at (x, y), scaled radially by ``scale``, on a full array."""
        out = np.zeros(shape, np.float32)
        window = self.window(x, y, scale)
        if window is None:
            return out
        (r0, r1, c0, c1), patch = window
        out[r0:r1, c0:c1] = patch
        return out

    def window(self, x: float, y: float, scale: float = 1.0):
        """A small patch holding the kernel at (x, y): ((r0, r1, c0, c1), values)."""
        span = self.reach * scale
        r0, r1 = int(np.floor(y - span)), int(np.ceil(y + span)) + 1
        c0, c1 = int(np.floor(x - span)), int(np.ceil(x + span)) + 1
        rows, cols = np.ogrid[r0:r1, c0:c1]
        distance = np.sqrt((cols - x) ** 2 + (rows - y) ** 2) / scale
        values = np.interp(distance, self.radius, self.profile, right=0.0).astype(np.float32)
        return (r0, r1, c0, c1), values


def _fit_power_dome(radius: np.ndarray, profile: np.ndarray) -> tuple[float, float]:
    """(s, k) of exp(-(r/s)^k) through a radial profile, by least squares on log(-log p)."""
    use = (profile > 0.05) & (profile < 0.9) & (radius > 0)
    if use.sum() < 4:
        return 4.0, FALLBACK_K
    x, y = np.log(radius[use]), np.log(-np.log(profile[use]))
    k, intercept = np.polyfit(x, y, 1)
    k = float(np.clip(k, 1.4, 5.0))
    return float(np.exp(-intercept / k)), k


def _isolated_peaks(smooth: np.ndarray, prep: Prepared, floor: float, radius_guess: float):
    """Local maxima with no comparable neighbour nearby and no saturation in them."""
    centres, heights = _local_peaks(smooth, prep, floor, max(2, int(0.6 * radius_guess)))
    if len(centres) == 0:
        return np.zeros((0, 2), int)
    grown = cv2.dilate(prep.saturated.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    centres, heights = centres[~grown[centres[:, 0], centres[:, 1]]], heights[~grown[centres[:, 0], centres[:, 1]]]
    if len(centres) < 2:
        return centres
    from scipy.spatial import cKDTree
    tree = cKDTree(centres[:, ::-1].astype(float))
    alone = []
    for i, (point, height) in enumerate(zip(centres[:, ::-1].astype(float), heights)):
        near = tree.query_ball_point(point, ISOLATION * radius_guess)
        alone.append(all(j == i or heights[j] < 0.25 * height for j in near))
    return centres[np.array(alone, bool)]


def _radial_stack(signal: np.ndarray, centres: np.ndarray, reach: float) -> np.ndarray:
    """Median radial profile of the given peaks, normalised to 1 at the centre.

    Measured on the untouched signal, not a blurred copy, so the kernel is the colony itself
    and not the colony convolved with a smoothing filter. Hundreds of colonies and 24 rays
    each take the noise out instead. The floor of each colony is the minimum along its own
    rays, so colonies sitting on the raised glow of a dense area are handled like the rest.
    """
    angles = np.linspace(0, 2 * np.pi, RAYS, endpoint=False)
    sample = np.arange(0, reach + 0.25, 0.25)
    rows = centres[:, 0, None, None] + sample[None, None, :] * np.sin(angles)[None, :, None]
    cols = centres[:, 1, None, None] + sample[None, None, :] * np.cos(angles)[None, :, None]
    rays = ndimage.map_coordinates(signal, [rows.ravel(), cols.ravel()], order=1,
                                   mode="nearest").reshape(rows.shape)
    floor = np.clip(rays.min(axis=(1, 2), keepdims=True), 0, None)
    top = ndimage.uniform_filter(signal, 3)[centres[:, 0], centres[:, 1]]   # robust peak height
    height = top[:, None, None] - floor
    scaled = (rays - floor) / np.maximum(height, 1e-6)
    # a ray that rises again has run into a neighbour: cut it there
    rising = np.diff(scaled, axis=-1, prepend=scaled[:, :, :1]) > 0.02
    cut = np.cumsum(rising, axis=-1) > 0
    return np.nanmedian(np.where(cut, np.nan, scaled).reshape(-1, len(sample)), axis=0)


def measure_kernel(prep: Prepared, colour: str, scale: Scale) -> Kernel:
    """The colony kernel of one colour on one plate, from its own isolated colonies."""
    smooth = blur(prep.signal[colour], 1)
    guess = scale.radius
    reach = 3.2 * guess
    centres = _isolated_peaks(smooth, prep, scale.floor, guess)
    if len(centres) >= MIN_PEAKS:
        # keep only colonies whose own half-brightness radius matches the plate's width, so
        # that a blend that slipped through the isolation test does not widen the kernel
        own, _ = half_radii(smooth, centres, smooth[centres[:, 0], centres[:, 1]])
        half = scale.width * np.log(2) ** (1 / FALLBACK_K)
        centres = centres[np.isfinite(own) & (own > WIDTH_BAND[0] * half)
                          & (own < WIDTH_BAND[1] * half)]
    sample = np.arange(0, reach + 0.25, 0.25)
    if len(centres) >= MIN_PEAKS:
        profile = _radial_stack(prep.signal[colour], centres, reach)
        profile[0] = 1.0
        profile = np.minimum.accumulate(np.nan_to_num(profile, nan=0.0))   # monotone by construction
        if (profile < PROFILE_FLOOR).any():
            last = int(np.argmax(profile < PROFILE_FLOOR)) + 1
            radius, profile = sample[:last], np.clip(profile[:last], 0, 1)
            width, exponent = _fit_power_dome(radius, profile)
            return Kernel(radius, profile.astype(np.float32), width, exponent, len(centres), "measured")
    # fallback: the parametric dome with the plate's estimated width
    width, exponent = scale.width, FALLBACK_K
    radius = sample[sample <= width * np.log(1 / PROFILE_FLOOR) ** (1 / exponent)]
    profile = np.exp(-np.maximum(radius / width, 1e-9) ** exponent)
    return Kernel(radius, profile.astype(np.float32), width, exponent, len(centres), "parametric")


def noise_level(prep: Prepared, colour: str) -> float:
    """Read-noise sigma of one channel, from the agar away from colonies."""
    signal = prep.signal[colour]
    smooth = blur(signal, 1)
    quiet = prep.dish & (smooth < 4.0) & ~prep.saturated
    if quiet.sum() < 2000:
        quiet = prep.dish & ~prep.saturated
    values = signal[quiet]
    return max(1.4826 * float(np.median(np.abs(values - np.median(values)))), 0.5)


def weights(signal: np.ndarray, sigma: float) -> np.ndarray:
    """1 / sigma per pixel, with the model error of bright pixels included.

    ``REL_ERROR`` x brightness is the share by which one radially symmetric kernel typically
    misses a real colony. Without it, bright colonies dominate the fit and the method invents
    extra colonies in their wings.
    """
    level = np.clip(blur(signal, 1), 0, None)
    return (1.0 / np.sqrt(sigma ** 2 + (REL_ERROR * level) ** 2)).astype(np.float32)


def plate_shape(prep: Prepared, radius: float | None = None) -> tuple[dict, Kernel]:
    """One colony shape for the whole plate, and the brightness scale of each colour.

    **How big a colony is, is a property of the plate, not of the channel**: both strains grow
    on the same agar for the same time, and the optics are the same, so the width and the
    profile are measured once, from whichever channel offers more measurable colonies. How
    *bright* a colony is does differ between channels (cy2 and cy3 backgrounds differ by a
    factor of five on some plates), so the floor and the typical height stay per colour.

    Measuring the shape from the better channel matters most on sparse plates: on
    ``20260305_ms1`` almost every green colony is clipped at the top, so the width can only be
    measured on the faint red remnant of the same colonies -- and a width guessed instead
    would shatter each big colony into a ring of small ones, which is exactly how the earlier
    Hough prototype filled sparse plates with false circles.
    """
    scales = {c: plate_scale(prep, c, radius) for c in ("green", "red")}
    best = max(("green", "red"), key=lambda c: scales[c].peaks)
    width = scales[best].width
    for colour in ("green", "red"):
        scales[colour] = Scale(width, scales[colour].typical, scales[colour].floor,
                               scales[colour].peaks)
    kernels = {c: measure_kernel(prep, c, scales[c]) for c in ("green", "red")}
    shape = max(("green", "red"), key=lambda c: (kernels[c].source == "measured", kernels[c].peaks))
    return scales, kernels[shape]


__all__ = ["Kernel", "Scale", "measure_kernel", "plate_shape", "plate_scale", "noise_level",
           "weights", "prepare", "Prepared"]
