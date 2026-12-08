"""A viewer for the counted plates. It shows stored results and changes nothing.

Run ``scripts/precompute.py`` first: this window only reads what that wrote. There is no save
button and no editing, by design — it is here to show what the algorithm does on every plate.
"""

from pathlib import Path

import napari
import numpy as np
import pandas as pd
from qtpy.QtWidgets import QCheckBox, QLabel, QListWidget, QVBoxLayout, QWidget

from semafor.paths import COLONY_DIR, PLATE_DIR
from semafor.plates import load_plate

COLOURS = {"green": "#1baf7a", "red": "#eb6834", "ambiguous": "#f0c330"}
HELP = """\
<b>Click a plate</b> in the list, or press <b>N</b> / <b>B</b> for the next and previous one.<br><br>
<b>G</b> / <b>R</b> / <b>A</b> show or hide the green, red and ambiguous colonies<br>
<b>V</b> show or hide all of them<br>
<b>Mouse wheel</b> zoom, <b>drag</b> to move around<br><br>
Nothing here can be changed or saved.
"""


class Demo:
    """Shows one plate at a time, with the colonies the algorithm found on it."""

    def __init__(self, plates: list[str]) -> None:
        self.plates = plates
        self.index = -1
        self.viewer = napari.Viewer(title="semafor: counted plates")
        self.counts = QLabel()
        self.counts.setWordWrap(True)
        self.chooser = QListWidget()
        self.chooser.addItems(plates)
        self.chooser.currentRowChanged.connect(self.show)
        self.boxes = {label: QCheckBox(label) for label in COLOURS}
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(self.counts)
        for label, box in self.boxes.items():
            box.setChecked(True)
            box.stateChanged.connect(lambda _, name=label: self._apply(name))
            layout.addWidget(box)
        layout.addWidget(self.chooser, stretch=1)
        self.viewer.window.add_dock_widget(panel, name="Plates", area="right")
        for key, label in (("g", "green"), ("r", "red"), ("a", "ambiguous")):
            self.viewer.bind_key(key, lambda _, name=label: self._toggle(name), overwrite=True)
        self.viewer.bind_key("v", lambda _: self._toggle_all(), overwrite=True)
        self.viewer.bind_key("n", lambda _: self.show(self.index + 1), overwrite=True)
        self.viewer.bind_key("b", lambda _: self.show(self.index - 1), overwrite=True)
        self.show(0)

    def show(self, index: int) -> None:
        """Draws the plate at position ``index`` and the colonies found on it."""
        if not 0 <= index < len(self.plates) or index == self.index:
            return
        self.index = index
        name = self.plates[index]
        plate = load_plate(PLATE_DIR / f"{name}.png")
        self.viewer.layers.clear()
        top = float(np.percentile(np.maximum(plate.green, plate.red), 99.7))
        for channel, title, colormap in ((plate.green, "cy2 (green)", "green"),
                                         (plate.red, "cy3 (red)", "red")):
            self.viewer.add_image(channel, name=title, colormap=colormap, blending="additive",
                                  contrast_limits=(float(np.percentile(channel, 5)), top))
        colonies = self._colonies(name)
        for label, colour in COLOURS.items():
            part = colonies[colonies["label"] == label] if len(colonies) else colonies
            self.viewer.add_points(
                part[["y", "x"]].to_numpy(dtype=float) if len(part) else np.empty((0, 2)),
                name=label, size=2 * part["radius"].to_numpy(dtype=float) if len(part) else 10,
                face_color="transparent", border_color=colour, border_width=0.15,
                visible=self.boxes[label].isChecked())
        self.viewer.reset_view()
        self.chooser.setCurrentRow(index)
        found = colonies["label"].value_counts() if len(colonies) else {}
        line = " &nbsp; ".join(f"{label}: <b>{found.get(label, 0)}</b>" for label in COLOURS)
        self.counts.setText(f"<b>{name}</b> &nbsp; ({index + 1} of {len(self.plates)})<br>"
                            f"total: <b>{len(colonies)}</b><br>{line}<br><br>{HELP}")

    def _colonies(self, name: str) -> pd.DataFrame:
        """The stored colonies of one plate, or an empty table if it has not been counted."""
        path = COLONY_DIR / f"{name}.csv"
        if not path.exists():
            return pd.DataFrame(columns=["x", "y", "radius", "label"])
        return pd.read_csv(path)

    def _apply(self, label: str) -> None:
        if label in self.viewer.layers:
            self.viewer.layers[label].visible = self.boxes[label].isChecked()

    def _toggle(self, label: str) -> None:
        self.boxes[label].setChecked(not self.boxes[label].isChecked())

    def _toggle_all(self) -> None:
        show = not all(box.isChecked() for box in self.boxes.values())
        for box in self.boxes.values():
            box.setChecked(show)


def run() -> None:
    """Opens the window on every plate that has been counted."""
    plates = sorted(path.stem for path in PLATE_DIR.glob("*.png"))
    if not plates:
        raise SystemExit(f"no plates in {PLATE_DIR}")
    if not COLONY_DIR.exists():
        raise SystemExit("nothing counted yet: run  uv run python scripts/precompute.py")
    Demo(plates)
    napari.run()
