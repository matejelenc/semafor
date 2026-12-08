"""Counting the colonies of one plate: the public entry point.

Per plate:

1. ``prepare`` -- background, saturation mask, and the nonlinear per-plate leak
   curve, which already works and is reused unchanged.
2. One colony kernel, measured from the plate's own isolated colonies. Shape is a property
   of the plate, not of the channel; brightness is not, so the faintness floor stays per
   colour.
3. One independent sparse-recovery problem per block of the plate, per colour.
4. Green and red lists merged: a colony seen in both channels at one place is one colony.
5. Brightness and colour measured exactly as the app does, so the per-channel faintness
   floors (``green_min`` / ``red_min``) can be applied afterwards, to the table and not to
   the image.
"""


from dataclasses import dataclass

import numpy as np
import pandas as pd

from semafor import recover as engine
from semafor import kernels
from semafor.kernels import Kernel
from semafor.colour import DISC, T_GREEN, T_RED, label_from_ratio, measure
from semafor.prepare import COMPRESSED, REMNANT, Prepared, prepare
from semafor.stats import VISIBLE, visible_radius
from semafor.plates import Plate

# The app's default ignored band along the dish wall is 1 % of its radius, which is about 5 px.
# That is enough for a detector whose threshold sits high, and not enough for one whose
# faintness floor is low: the wall and the rim glow, and `figures/sparse_plates.png` shows an
# arc of detections following them on 20260305_ms2. The app already exposes this as
# `plate_margin` with a range of 0 to 0.1.
PLATE_MARGIN = 0.04

_CACHE: dict = {}
CACHE_PLATES = False          # tuning only; never on when timing
FLOOR_SHARE = 0.5             # default faintness floor, as a share of clump_lib's a_min


@dataclass
class Setup:
    """Everything taken from the whole plate, before any block is solved."""

    prep: Prepared
    scale: dict
    kernel: Kernel
    sigma: dict
    weight: dict
    usable: np.ndarray


def plate_setup(plate: Plate, radius: float | None = None) -> Setup:
    """Per-plate statistics. Must come from the whole plate even when only a region is scored.

    Args:
        plate: The aligned plate.
        radius: The visible colony radius in px, if an expert gives it. ``None`` measures it
            from the plate, which is what normal use does. Supplying it is how to separate a
            failure of the solver from a failure of the size estimator.
    """
    key = (plate.name, radius)
    if CACHE_PLATES and key in _CACHE:
        return _CACHE[key]
    prep = prepare(plate, PLATE_MARGIN)
    scale, kernel = kernels.plate_shape(prep, radius)
    sigma = {c: kernels.noise_level(prep, c) for c in ("green", "red")}
    weight = {c: kernels.weights(prep.signal[c], sigma[c]) for c in ("green", "red")}
    setup = Setup(prep, scale, kernel, sigma, weight, prep.dish)
    if CACHE_PLATES:
        _CACHE[key] = setup
    return setup


def _visible_radius(kernel: kernels.Kernel, scale: float) -> float:
    """Radius at which the kernel has fallen to 25 % of its height, as the app draws it."""
    below = np.flatnonzero(kernel.profile <= VISIBLE)
    edge = float(kernel.radius[below[0]]) if len(below) else float(kernel.radius[-1])
    return max(scale * edge, 1.5)


def _channel(setup: Setup, colour: str, tau: float, floor: float, region=None,
             split: bool | None = None) -> pd.DataFrame:
    """Sparse recovery on one channel of one plate."""
    kernel = setup.kernel
    signal = setup.prep.signal[colour]
    own_saturated = setup.prep.raw[colour] >= COMPRESSED
    # a pixel saturated only in the *other* channel has an unreliable unmixing: leave it out
    usable = setup.usable & ~(setup.prep.saturated & ~own_saturated)
    blocks = engine.make_blocks(signal, setup.weight[colour], usable,
                                       own_saturated & setup.usable, setup.sigma[colour],
                                       kernel.reach, region)
    rows = []
    for block in blocks:
        atoms, amplitudes = engine.solve_block_greedy(
            block, kernel, tau, floor, setup.scale[colour].width, split)
        r0, _, c0, _ = block.box
        core = block.core
        for (x, y, scale), amplitude in zip(atoms, amplitudes[:len(atoms)]):
            X, Y = x + c0, y + r0
            if not (core[0] <= Y < core[1] and core[2] <= X < core[3]):
                continue        # a colony in a facet's margin belongs to the facet next door
            rows.append({"x": X, "y": Y, "A": float(amplitude),
                         "s": scale * kernel.width, "radius": _visible_radius(kernel, scale),
                         "scale": scale, "colour": colour})
    return pd.DataFrame(rows, columns=["x", "y", "A", "s", "radius", "scale", "colour"])


COLUMNS = ["x", "y", "label", "signal", "radius", "A", "s", "scale", "colour", "log_ratio"]


def _finish(setup: Setup, table: pd.DataFrame) -> pd.DataFrame:
    """Measures colour and brightness the way the app does, and labels."""
    if len(table) == 0:
        return pd.DataFrame(columns=COLUMNS)
    green = np.clip(setup.prep.signal["green"], 0, None)
    red = np.clip(setup.prep.signal["red"], 0, None)
    table = table.reset_index(drop=True)
    table["log_ratio"], table["signal"] = measure(green, red, table, DISC)
    table["label"] = label_from_ratio(table["log_ratio"].to_numpy(), T_GREEN, T_RED)
    return table


def count_colonies(plate: Plate, region=None, tau: float = engine.TAU,
            green_min: float | None = None, red_min: float | None = None,
            radius: float | None = None, split: bool | None = None) -> pd.DataFrame:
    """Counts the colonies of one plate by sparse recovery.

    Args:
        plate: The aligned plate.
        region: ``(x0, y0, size)`` to restrict the expensive work to one square; per-plate
            statistics are still taken from the whole plate.
        tau: How many sigma a new colony must add to the fit. The method's only real knob.
        radius: Visible colony radius in px, if an expert gives it instead of letting the plate
            be measured. The app already has this control for the other methods.
        split: Whether to ask of every colony whether it is really two. ``None`` uses
            ``sparse.SPLIT`` (off). Turn it on for crowded plates: it is the only setting here
            that resolves colonies closer than one width, and it over-counts on everything less
            crowded than that. See FINDINGS.md section 3.3b.
        green_min, red_min: The two expert faintness floors, in **deconvolved** counts: a
            colony is dropped if its own fitted height is below the floor of its channel.
            ``None`` uses ``FLOOR_SHARE`` x the plate's own measured floor, where that floor is
            ``clump_lib``'s rule ``max(20, 0.3 x typical colony height)``. Being the fitted
            height rather than a mean over a disc, it is not inflated by the neighbours inside
            a clump, which is what makes it usable on dense plates at all. Filtering happens
            after the fit, never on the image. **This is the method's one real knob**: ``tau``
            turns out to make almost no difference at the floors that matter (FINDINGS.md 3).

    Returns:
        A table with ``x``, ``y``, ``label``, ``signal``, ``radius``, ``A`` and ``log_ratio``.
    """
    setup = plate_setup(plate, radius)
    floors = {"green": green_min, "red": red_min}
    found = {}
    for colour in ("green", "red"):
        floor = (FLOOR_SHARE * setup.scale[colour].floor if floors[colour] is None
                 else floors[colour])
        table = _channel(setup, colour, tau, floor, region, split)
        found[colour] = table[table.A >= floor].reset_index(drop=True)
    both = merge(found["green"], found["red"])
    return _finish(setup, both)




def merge(green: pd.DataFrame, red: pd.DataFrame, remnant: float = REMNANT) -> pd.DataFrame:
    """A colony seen in both channels at one place is one colony.

    If one of the two is much fainter (< ``remnant`` of the other) it is leftover bleed-through
    and is dropped; otherwise both are kept as one colony labelled 'both'.
    """
    from scipy.spatial import cKDTree
    green, red = green.copy(), red.copy()
    green["keep"], red["keep"] = True, True
    green["label"], red["label"] = "green", "red"
    if len(green) and len(red):
        tree = cKDTree(red[["x", "y"]].to_numpy())
        for i, row in enumerate(green.itertuples()):
            for j in tree.query_ball_point((row.x, row.y), 0.6 * (row.s + red.s.max())):
                other = red.iloc[j]
                if not red.keep.iat[j] or np.hypot(row.x - other.x, row.y - other.y) > 0.6 * (row.s + other.s):
                    continue
                if row.A < remnant * other.A:
                    green.iat[i, green.columns.get_loc("keep")] = False
                elif other.A < remnant * row.A:
                    red.iat[j, red.columns.get_loc("keep")] = False
                else:
                    red.iat[j, red.columns.get_loc("keep")] = False
                    green.iat[i, green.columns.get_loc("label")] = "both"
                break
    out = pd.concat([green[green.keep], red[red.keep]], ignore_index=True)
    return out.drop(columns="keep")


