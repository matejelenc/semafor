"""Tests for the algorithm and the viewer.

The window test needs a display and skips itself without one; everything else is quick.
"""

import os

import numpy as np
import pandas as pd
import pytest

from semafor import count_colonies, load_plate
from semafor.colour import T_GREEN, T_RED, label_from_ratio
from semafor.count import merge
from semafor.paths import PLATE_DIR
from semafor.prepare import dish_circle, prepare
from semafor.synthetic import synthetic


@pytest.fixture(scope="module")
def sparse_plate():
    """A real plate with few, well-separated colonies: the fastest honest end-to-end case."""
    return load_plate(PLATE_DIR / "20260305_ms1.png")


def test_dish_is_found_on_a_synthetic_plate():
    plate, _ = synthetic(separation=3.0)
    x, y, radius = dish_circle(plate)
    assert radius == pytest.approx(0.43 * plate.green.shape[0], rel=0.02)
    assert x == pytest.approx(plate.green.shape[1] / 2, abs=5)


def test_background_and_leak_are_removed():
    plate, truth = synthetic(separation=3.0, leak=0.35)
    prep = prepare(plate)
    # the agar glow is gone: away from colonies the signal sits near zero
    assert abs(float(np.median(prep.signal["green"][prep.dish]))) < 5
    # the green colonies' leak into red is largely gone, so red stays near zero everywhere
    assert float(np.percentile(prep.signal["red"][prep.dish], 99)) < 40


def test_well_separated_colonies_are_all_found():
    plate, truth = synthetic(separation=3.0)
    found = count_colonies(plate)
    assert len(found) == pytest.approx(len(truth), rel=0.1)


def test_touching_colonies_are_split():
    """The whole point: a pair one width apart must be counted as two, not one."""
    plate, truth = synthetic(separation=1.0)
    found = count_colonies(plate, split=True)
    assert len(found) >= 0.9 * len(truth)


def test_counting_a_real_plate_is_deterministic(sparse_plate):
    first, second = count_colonies(sparse_plate), count_colonies(sparse_plate)
    assert len(first) == len(second)
    assert np.allclose(np.sort(first["x"]), np.sort(second["x"]))


def test_a_real_sparse_plate_needs_its_floor_raised(sparse_plate):
    """A person counted 17 colonies here. The default floor is far too low for this plate.

    This is the known weak spot, kept as a test so it cannot be forgotten: on a plate of few
    big colonies the detector proposes many faint extras, and only the faintness floor removes
    them. See internal.md, "where it is weak".
    """
    assert len(count_colonies(sparse_plate)) > 50                       # default: too many
    assert 10 <= len(count_colonies(sparse_plate, green_min=60, red_min=60)) <= 30


def test_faintness_floors_only_remove(sparse_plate):
    many = count_colonies(sparse_plate, green_min=0, red_min=0)
    few = count_colonies(sparse_plate, green_min=120, red_min=120)
    assert len(few) <= len(many)


def test_colour_thresholds():
    labels = label_from_ratio(np.array([-1.2, -0.2, 0.5]), T_GREEN, T_RED)
    assert list(labels) == ["green", "ambiguous", "red"]


def _colony(x, y, height, width=5.0):
    """One row in the form the per-channel tables use: position, width ``s``, height ``A``."""
    return pd.DataFrame({"x": [x], "y": [y], "s": [width], "A": [height]})


def test_merge_joins_one_colony_seen_in_both_channels():
    """Equally bright in both channels at one place: one colony, labelled 'both'."""
    joined = merge(_colony(10.0, 10.0, 100.0), _colony(10.4, 10.2, 90.0))
    assert len(joined) == 1
    assert joined["label"].iat[0] == "both"


def test_merge_drops_the_fainter_leftover_of_bleed_through():
    """A faint echo of a bright green colony in the red channel is leak, not a colony."""
    joined = merge(_colony(10.0, 10.0, 100.0), _colony(10.2, 10.1, 20.0))
    assert len(joined) == 1
    assert joined["label"].iat[0] == "green"


def test_merge_keeps_colonies_that_are_far_apart():
    joined = merge(_colony(10.0, 10.0, 100.0), _colony(60.0, 60.0, 100.0))
    assert len(joined) == 2


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display")
def test_the_viewer_opens_and_switches_plates():
    napari = pytest.importorskip("napari")
    from qtpy.QtWidgets import QApplication

    from semafor.demo import Demo
    from semafor.paths import COLONY_DIR

    plates = sorted(path.stem for path in COLONY_DIR.glob("*.csv"))[:2]
    if len(plates) < 2:
        pytest.skip("run scripts/precompute.py first")
    demo = Demo(plates)
    QApplication.processEvents()
    assert {"green", "red", "ambiguous"} <= {layer.name for layer in demo.viewer.layers}
    demo.show(1)
    QApplication.processEvents()
    assert demo.index == 1
    demo._toggle("green")
    assert demo.viewer.layers["green"].visible is False
