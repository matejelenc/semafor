"""Plates built from known colonies, for testing and for measuring decomposition.

A real plate has no answer key: where two colonies touch, even an expert's count varies. A
synthetic plate does. Pairs are placed at a known separation, in colony widths, so "did it
split this pair?" has an exact answer, and the whole merged-colony problem can be measured
without a person.
"""

import numpy as np
import pandas as pd

from semafor.plates import Plate


def add_dome(image: np.ndarray, x: float, y: float, height: float, width: float, k: float = 2.4,
             reach: float = 4.0) -> None:
    """Adds ``height * exp(-(r/width)^k)`` to ``image`` in place, out to ``reach`` widths."""
    span = int(np.ceil(reach * width))
    r0, r1 = max(int(y) - span, 0), min(int(y) + span + 1, image.shape[0])
    c0, c1 = max(int(x) - span, 0), min(int(x) + span + 1, image.shape[1])
    if r0 >= r1 or c0 >= c1:
        return
    rows, cols = np.ogrid[r0:r1, c0:c1]
    radius = np.sqrt((cols - x) ** 2 + (rows - y) ** 2) / width
    image[r0:r1, c0:c1] += height * np.exp(-np.maximum(radius, 1e-6) ** k)


def synthetic(separation: float, n: int = 120, size: int = 1113, width: float = 5.0, height: float = 120.0,
              noise: float = 3.0, agar: tuple[float, float] = (60.0, 12.0), leak: float = 0.35,
              saturate: bool = False, seed: int = 0) -> tuple[Plate, pd.DataFrame]:
    """A whole plate of ``n`` colony pairs ``separation`` x width apart, with known centres.

    The plate is built to look like a real export, so any method runs on it unchanged: a dish
    of glowing agar inside a bright inner wall, dark outside, Gaussian noise, and a share
    ``leak`` of the green light appearing in the red channel. Pairs sit on a wide grid, so only
    the two colonies of a pair interact and "did it split this pair?" has an exact answer.

    Args:
        separation: Distance between the two centres of a pair, in colony widths.
        n: Number of pairs.
        size: Side of the image.
        width: Colony width ``s`` of the dome ``A * exp(-(r/s)^2.4)``.
        height: Typical colony height above the agar; each colony varies by +-30 %.
        noise: Standard deviation of the read noise.
        agar: Agar brightness in cy2 and cy3. On real plates the agar glows green.
        leak: Share of green light that also appears in the red channel.
        saturate: Clip at 255, as the real exports do.
        seed: Random seed.

    Returns:
        The plate, and a table of the true centres with the columns ``x``, ``y``, ``label``
        and ``pair``.
    """
    rng = np.random.default_rng(seed)
    centre, wall = size / 2, 0.43 * size
    rows, cols = np.ogrid[:size, :size]
    distance = np.sqrt((cols - centre) ** 2 + (rows - centre) ** 2)
    colonies = np.zeros((size, size), np.float32)
    truth = []
    per_side = int(np.ceil(np.sqrt(n)))
    span = 1.4 * wall                      # colonies stay well inside the wall
    step = span / per_side
    for i in range(n):
        cx = centre - span / 2 + step * (0.5 + i % per_side)
        cy = centre - span / 2 + step * (0.5 + i // per_side)
        angle = rng.uniform(0, 2 * np.pi)
        offset = 0.5 * separation * width
        for sign in (-1, 1):
            x, y = cx + sign * offset * np.cos(angle), cy + sign * offset * np.sin(angle)
            if np.hypot(x - centre, y - centre) > 0.8 * wall:
                continue
            add_dome(colonies, x, y, height * rng.uniform(0.7, 1.3), width)
            truth.append({"x": x, "y": y, "label": "green", "pair": i})
    dish = distance < wall
    ring = np.abs(distance - wall) < 2.0   # the bright inner wall, which dish_circle looks for
    green = np.where(dish, agar[0], 0.1 * agar[0]) + 0.6 * agar[0] * ring + colonies
    red = np.where(dish, agar[1], 0.1 * agar[1]) + 0.6 * agar[1] * ring + leak * colonies
    green = green + rng.normal(0, noise, green.shape)
    red = red + rng.normal(0, noise, red.shape)
    top = 255.0 if saturate else np.inf
    plate = Plate(name=f"synthetic_sep{separation:g}", green=np.clip(green, 0, top).astype(np.float32),
                  red=np.clip(red, 0, top).astype(np.float32))
    return plate, pd.DataFrame(truth)


