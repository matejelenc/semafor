"""Annotating a few small dense regions from scratch, as a fair test of colony detectors.

The existing annotations were made by correcting the detector's output, so they favour it.
Here no predictions are shown: you click the centre of every colony in the white square.

Run with ``uv run python scripts/annotate_regions.py``. Every click is saved immediately to
``data/reference_regions/``, so you can close the window and continue later.

``--holdout`` annotates ``HOLDOUT_REGIONS`` instead and writes to
``data/reference_regions/holdout/``. Those are kept back as a test set: they are scored only
at the end, so nothing can be tuned on them.
"""

import sys
from pathlib import Path

import napari
import numpy as np
import pandas as pd
from napari.layers import Points
from qtpy.QtWidgets import QLabel

from semafor import load_plate
from semafor.paths import PLATE_DIR, ROOT

OUTPUT_DIR = ROOT / "data" / "reference_regions"
REGIONS = [  # plate, x and y of the top-left corner of the square, side of the square
    ("20251204_m3", 540, 520, 100),  # touching colonies of one colour
    ("20260115_d3", 740, 260, 100),  # big touching colonies
    ("20260527_3_6", 460, 680, 100),  # two colours on top of each other
    ("20260730_s4", 600, 640, 100),  # many small colonies of both colours
]
HOLDOUT_DIR = OUTPUT_DIR / "holdout"
HOLDOUT_REGIONS = [  # kept back as a test set: annotate these without looking at any prediction
    ("20260305_ms2", 0, 0, 1113),  # a whole sparse plate of big colonies, both colours
    ("20260727_r2", 420, 340, 100),  # typical medium density, two colours, chains
    ("20260730_r4", 260, 440, 100),  # dense, with saturated (clipped) colonies
    ("20260727_4", 375, 650, 100),  # the plate whose whole-plate count the methods disagree on
    # chosen because the methods disagree most there, so each click settles the most;
    # the cheap ones come first, and clicks are saved as you go
    ("20260305_ms3", 550, 550, 100),  # a few clean colonies: do the methods invent any?
    ("20260527_s3_7", 250, 200, 100),  # two big colonies merged into one blob
    ("20251204_d1", 300, 800, 100),  # large diffuse colonies, nothing else
    ("20260527_4_6", 300, 550, 100),  # a chain of colonies, the known weak spot
    ("20260730_2", 450, 150, 100),  # dense bright colonies, heavily overlapping
    ("20260730_s2", 850, 500, 100),  # small colonies and big blobs together
]
REPEAT_DIR = HOLDOUT_DIR / "repeat"
MARGIN = 12  # visible area around the square, in pixels
COLORS = {"green": "lime", "red": "red", "ambiguous": "yellow"}
HELP = """\
<b>Click</b> the centre of every colony whose centre is inside the white square.<br><br>
<b>G</b> / <b>R</b> / <b>A</b> next clicks are green / red / ambiguous<br>
<b>D</b> delete the dot under the mouse<br>
<b>N</b> / <b>B</b> next / previous region<br>
<b>Mouse wheel</b> zoom, hold <b>Space</b> and drag to pan<br><br>
Use <i>ambiguous</i> when you cannot tell the colour. If two colonies overlap, click both.<br>
Clicks are saved immediately, and you can close the window at any time.
"""


class RegionAnnotator:
    """napari viewer that goes through a list of regions one at a time."""

    def __init__(self, regions: list[tuple] = REGIONS, output_dir: Path = OUTPUT_DIR) -> None:
        self.regions, self.output_dir = regions, output_dir
        self.viewer = napari.Viewer(title="semafor: annotate regions")
        self.points: Points | None = None
        self.index = -1
        self.label = "green"
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.viewer.window.add_dock_widget(self.status, name="Region", area="right")
        self.viewer.bind_key("g", lambda _: self.set_label("green"), overwrite=True)
        self.viewer.bind_key("r", lambda _: self.set_label("red"), overwrite=True)
        self.viewer.bind_key("d", lambda _: self.delete_under_mouse(), overwrite=True)
        self.viewer.bind_key("n", lambda _: self.go_to(self.index + 1), overwrite=True)
        self.viewer.bind_key("b", lambda _: self.go_to(self.index - 1), overwrite=True)
        self.go_to(0)

    def path(self) -> Path:
        """Returns the file of the current region."""
        plate, x, y, _ = self.regions[self.index]
        return self.output_dir / f"{plate}_x{x}_y{y}.csv"

    def go_to(self, index: int) -> None:
        """Shows the region at position ``index``, with the dots already saved for it."""
        if not 0 <= index < len(self.regions):
            return
        self.index = index
        name, x, y, size = self.regions[index]
        plate = load_plate(PLATE_DIR / f"{name}.png")
        y0, x0 = max(0, y - MARGIN), max(0, x - MARGIN)
        window = (slice(y0, y + size + MARGIN), slice(x0, x + size + MARGIN))
        green, red = plate.green[window], plate.red[window]
        top = float(np.percentile(np.maximum(green, red), 99.7))

        self.viewer.layers.clear()
        for channel, title, colormap in ((green, "cy2 (green)", "green"), (red, "cy3 (red)", "red")):
            self.viewer.add_image(channel, name=title, colormap=colormap, blending="additive", translate=(y0, x0),
                                  contrast_limits=(float(np.percentile(channel, 5)), top), interpolation2d="cubic")
        square = np.array([[y, x], [y, x + size], [y + size, x + size], [y + size, x]])
        self.viewer.add_shapes(square, shape_type="rectangle", edge_color="white", face_color="transparent",
                               edge_width=0.4, name="region")
        saved = pd.read_csv(self.path()) if self.path().exists() else pd.DataFrame(columns=["x", "y", "label"])
        self.points = self.viewer.add_points(
            saved[["y", "x"]].to_numpy(dtype=float),
            features=pd.DataFrame({"label": pd.Categorical(saved["label"], categories=list(COLORS))}),
            feature_defaults={"label": self.label},
            size=max(2.5, size / 110),  # visible dots when a whole plate is shown
            face_color="label",
            face_color_cycle=COLORS,
            border_color="black",
            border_width=0.1,
            name="colonies",
        )
        self.points.bind_key("a", lambda _: self.set_label("ambiguous"), overwrite=True)  # otherwise: select all
        self.points.mode = "add"
        self.points.events.data.connect(self._on_edit)
        self.viewer.reset_view()
        self._show_status()

    def _on_edit(self, event) -> None:
        if event.action in ("added", "removed"):
            self.save()
            self._show_status()

    def save(self) -> None:
        """Saves the dots of the current region (in the pixel coordinates of the whole plate)."""
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame({"x": self.points.data[:, 1], "y": self.points.data[:, 0],
                              "label": self.points.features["label"].astype(str).to_numpy()})
        table.round({"x": 1, "y": 1}).to_csv(self.path(), index=False)

    def set_label(self, label: str) -> None:
        """Makes the next clicks add colonies of colour ``label``."""
        self.label = label
        self.points.feature_defaults["label"] = label
        self._show_status()

    def delete_under_mouse(self) -> None:
        """Deletes the dot closest to the mouse, if it is within 3 pixels."""
        if len(self.points.data):
            distance = np.linalg.norm(self.points.data - np.array(self.viewer.cursor.position)[-2:], axis=1)
            if distance.min() <= 3:
                self.points.selected_data = {int(distance.argmin())}
                self.points.remove_selected()
                self.points.feature_defaults["label"] = self.label  # selecting a dot changes the colour of new ones

    def _show_status(self) -> None:
        labels = self.points.features["label"]
        counts = " &nbsp; ".join(f"{label}: {(labels == label).sum()}" for label in COLORS)
        self.status.setText(f"<b>Region {self.index + 1} of {len(self.regions)}</b> ({self.regions[self.index][0]})<br>"
                            f"Next clicks: <b>{self.label}</b><br>{counts}<br><br>{HELP}")


if __name__ == "__main__":
    if "--repeat" in sys.argv:
        # Annotate regions you have already done, without seeing your earlier dots, into a
        # separate folder. Comparing the two passes measures how much your own annotation
        # varies, which is the ceiling no algorithm can be scored above.
        RegionAnnotator(HOLDOUT_REGIONS[:3], REPEAT_DIR)
    elif "--holdout" in sys.argv:
        RegionAnnotator(HOLDOUT_REGIONS, HOLDOUT_DIR)
    else:
        RegionAnnotator()
    napari.run()
