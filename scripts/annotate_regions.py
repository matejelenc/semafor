"""Annotating a few small dense regions from scratch, as a fair test of colony detectors.

The existing annotations were made by correcting the detector's output, so they favour it.
Here no predictions are shown: you click the centre of every colony in the white square.

Run with ``uv run python scripts/annotate_regions.py``. Every click is saved immediately to
``data/reference_regions/``, so you can close the window and continue later.
"""

from pathlib import Path

import napari
import numpy as np
import pandas as pd
from napari.layers import Points
from qtpy.QtWidgets import QLabel

from semafor import load_plate
from semafor.paths import PLATE_DIR, ROOT

OUTPUT_DIR = ROOT / "data" / "reference_regions"
REGIONS = [  # plate, x and y of the top-left corner of the square
    ("20251204_m3", 540, 520),  # touching colonies of one colour
    ("20260115_d3", 740, 260),  # big touching colonies
    ("20260527_3_6", 460, 680),  # two colours on top of each other
    ("20260730_s4", 600, 640),  # many small colonies of both colours
]
SIZE = 100  # side of the square, in pixels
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
    """napari viewer that goes through ``REGIONS`` one at a time."""

    def __init__(self) -> None:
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
        plate, x, y = REGIONS[self.index]
        return OUTPUT_DIR / f"{plate}_x{x}_y{y}.csv"

    def go_to(self, index: int) -> None:
        """Shows the region at position ``index``, with the dots already saved for it."""
        if not 0 <= index < len(REGIONS):
            return
        self.index = index
        name, x, y = REGIONS[index]
        plate = load_plate(PLATE_DIR / f"{name}.png")
        y0, x0 = max(0, y - MARGIN), max(0, x - MARGIN)
        window = (slice(y0, y + SIZE + MARGIN), slice(x0, x + SIZE + MARGIN))
        green, red = plate.green[window], plate.red[window]
        top = float(np.percentile(np.maximum(green, red), 99.7))

        self.viewer.layers.clear()
        for channel, title, colormap in ((green, "cy2 (green)", "green"), (red, "cy3 (red)", "red")):
            self.viewer.add_image(channel, name=title, colormap=colormap, blending="additive", translate=(y0, x0),
                                  contrast_limits=(float(np.percentile(channel, 5)), top), interpolation2d="cubic")
        square = np.array([[y, x], [y, x + SIZE], [y + SIZE, x + SIZE], [y + SIZE, x]])
        self.viewer.add_shapes(square, shape_type="rectangle", edge_color="white", face_color="transparent",
                               edge_width=0.4, name="region")
        saved = pd.read_csv(self.path()) if self.path().exists() else pd.DataFrame(columns=["x", "y", "label"])
        self.points = self.viewer.add_points(
            saved[["y", "x"]].to_numpy(dtype=float),
            features=pd.DataFrame({"label": pd.Categorical(saved["label"], categories=list(COLORS))}),
            feature_defaults={"label": self.label},
            size=2.5,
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
        self.status.setText(f"<b>Region {self.index + 1} of {len(REGIONS)}</b> ({REGIONS[self.index][0]})<br>"
                            f"Next clicks: <b>{self.label}</b><br>{counts}<br><br>{HELP}")


if __name__ == "__main__":
    RegionAnnotator()
    napari.run()
