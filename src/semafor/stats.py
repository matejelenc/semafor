"""Per-plate statistics: how big a colony is here, and how bright one has to be to count.

Colony size and brightness vary far more between plates than within one, which is why these
are measured per plate rather than fixed. Both come from the colonies the plate makes easy:
clear, isolated peaks. Everything the detector does afterwards is scaled by them.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import h_maxima

from semafor.prepare import MIN_HEIGHT, MIN_SHARE_OF_TYPICAL, Prepared, blur

VISIBLE = 0.25   # a colony's visible edge: where its profile has fallen to a quarter of its height


@dataclass
class Priors:
    s_lo: float = 1.5
    s_hi: float = 12.0
    k_lo: float = 1.6
    k_hi: float = 4.0
    k: float = 2.4
    a_min: float = 10.0       # faintest colony accepted
    s_typ: float = 5.0
    references: int = 0
    source: str = "estimated"
    typical: float = 80.0     # typical colony height on this plate (counts above background)
    group_level: float = 10.0 # smoothed signal above this joins a group



def visible_radius(s, k):
    """Radius where a dome A * exp(-(r/s)^k) falls to VISIBLE of its height."""
    return s * np.log(1 / VISIBLE) ** (1 / k)


def clear_peaks(smooth: np.ndarray, dish: np.ndarray, h: float = 10.0, floor: float = MIN_HEIGHT):
    """Local maxima standing >= h above the saddle to any brighter neighbour; (row, col) and height."""
    inner = cv2.erode(dish.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    peaks = h_maxima(np.clip(smooth, 0, None), h).astype(bool) & inner & (smooth > floor)
    regions, count = ndimage.label(peaks, structure=np.ones((3, 3)))
    if count == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    centres = np.array(ndimage.maximum_position(smooth, regions, np.arange(1, count + 1))).reshape(-1, 2)
    return centres, smooth[centres[:, 0], centres[:, 1]]


def half_radii(smooth: np.ndarray, centres: np.ndarray, heights: np.ndarray, rays: int = 16, reach: float = 40):
    """Per peak: median distance at which brightness falls halfway to its floor, along ``rays`` rays.

    The floor is the lowest value on any of the peak's rays (colonies in dense areas sit on a
    raised floor of glow; half of the absolute height would be reached far too far out). A ray
    that rises again before reaching half (it runs into a neighbour) is ignored; a peak needs at
    least half of its rays to count (NaN otherwise).
    """
    angles = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    r = np.arange(0, reach, 0.5)
    ys = centres[:, 0, None, None] + r[None, None, :] * np.sin(angles)[None, :, None]
    xs = centres[:, 1, None, None] + r[None, None, :] * np.cos(angles)[None, :, None]
    profile = ndimage.map_coordinates(smooth, [ys.ravel(), xs.ravel()], order=1, mode="nearest").reshape(ys.shape)
    floor = np.clip(profile.min(axis=(1, 2)), 0, None)
    heights = heights - floor
    half = (floor + heights / 2)[:, None, None]
    below = profile < half
    first = np.argmax(below, axis=-1)
    rose = (profile - np.minimum.accumulate(profile, axis=-1)) > 0.05 * heights[:, None, None]
    rose_before = (rose & (np.arange(len(r))[None, None, :] < first[..., None])).any(axis=-1)
    ok = below.any(axis=-1) & ~rose_before & (first > 0)
    i0 = np.maximum(first - 1, 0)
    p0 = np.take_along_axis(profile, i0[..., None], -1)[..., 0]
    p1 = np.take_along_axis(profile, first[..., None], -1)[..., 0]
    radius = r[i0] + 0.5 * (p0 - half[..., 0]) / np.maximum(p0 - p1, 1e-6)
    radius = np.where(ok, radius, np.nan)
    enough = ok.sum(axis=1) >= rays // 2
    return np.where(enough, np.nanmedian(np.where(enough[:, None], radius, 0), axis=1), np.nan), floor


def plate_priors(prep: Prepared, colour: str, radius: float | None = None, k: float = 2.4) -> Priors:
    """Typical colony size and brightness of one colour on one plate, and the limits from them.

    Args:
        radius: visible colony radius in px, if given by the user; otherwise estimated from the
            half-brightness radius of clear, unsaturated peaks.
        k: dome shape used to convert between radius and width (2 = Gaussian, larger = flatter).
    """
    smooth = blur(prep.signal[colour], 1)
    centres, heights = clear_peaks(smooth, prep.dish)
    unsaturated = ~prep.saturated[centres[:, 0], centres[:, 1]] if len(centres) else np.zeros(0, bool)
    radii, floors = half_radii(smooth, centres[unsaturated], heights[unsaturated]) if unsaturated.any() else (np.zeros(0),) * 2
    above = heights[unsaturated] - floors   # height above the local floor (glow), like the fitted A
    typical = float(np.median(above)) if len(above) >= 10 else 4 * MIN_HEIGHT
    a_min = max(MIN_HEIGHT, MIN_SHARE_OF_TYPICAL * typical)
    if radius is None:
        radii = radii[np.isfinite(radii)]
        s_typ = float(np.median(radii)) / np.log(2) ** (1 / k) if len(radii) >= 10 else 4.0
        source, references = "estimated", len(radii)
    else:
        s_typ, source, references = radius / np.log(1 / VISIBLE) ** (1 / k), "given", 0
    return Priors(s_lo=max(1.0, WIDTH_RANGE[0] * s_typ), s_hi=WIDTH_RANGE[1] * s_typ, k_lo=1.6, k_hi=4.5, k=k, a_min=a_min, s_typ=s_typ,
                  references=references, source=source, typical=typical, group_level=0.5 * a_min)


# ---------------------------------------------------------------------------------------------
# 5. Pass 2: fit every group
# ---------------------------------------------------------------------------------------------
