"""Interactive app for checking and correcting colony annotations, built on napari.

The app shows one plate at a time as a false-colour image (cy2 in green, cy3 in red) with
a circle around every colony. It starts from the person's saved annotation if there is one,
otherwise from the algorithm's prediction. Corrected colonies are saved as CSV files in
``data/annotations/``; a plate counts as checked once its file exists there.
"""

from pathlib import Path

import napari
import numpy as np
import pandas as pd
from napari.layers import Points
from qtpy.QtWidgets import QApplication, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from semafor.detection import plate_mask
from semafor.paths import ANNOTATION_DIR, PLATE_DIR, PREDICTION_DIR
from semafor.plates import load_plate, read_colonies, write_colonies

COLORS = {"green": "lime", "red": "red"}
HELP = """\
<b>Keys</b> (the <i>colonies</i> layer must be selected):<br>
<b>P</b> add mode: click to add a colony<br>
<b>S</b> select mode: click or drag a colony to select and move it; drag on empty space to select several<br>
<b>Z</b> pan/zoom mode (the mouse wheel zooms in every mode, hold <b>Space</b> to pan)<br>
<b>Delete</b> remove selected colonies<br>
<b>G</b> / <b>R</b> mark selected (and newly added) colonies green / red<br>
<b>[</b> / <b>]</b> shrink / grow selected colonies (or use the <i>point size</i> slider)<br>
<b>V</b> hide / show the circles<br>
<b>N</b> / <b>B</b> next / previous plate<br>
<b>Ctrl+S</b> save<br><br>
The plate is saved (= marked as checked) when you press Save, go to another plate, or
close the window after making changes. If an image looks too dark or bright, adjust the
<i>contrast limits</i> of the cy2 / cy3 layer.
"""


class AnnotationApp:
    """napari viewer with a side panel for going through plates and saving annotations."""

    def __init__(self, start: str | None = None) -> None:
        """Opens the app.

        Args:
            start: Name of the plate to show first. By default the first plate that has not
                been checked yet.
        """
        self.names = sorted(p.stem for p in PLATE_DIR.glob("*.png"))
        if not self.names:
            raise FileNotFoundError(f"No plates in {PLATE_DIR}. Run 'semafor convert' first.")
        if start is None:
            start = next((n for n in self.names if not self._annotation_path(n).exists()), self.names[0])
        self.viewer = napari.Viewer(title="semafor: colony annotation")
        self.points: Points | None = None
        self.index = -1
        self.changed = False
        self._build_panel()
        self.viewer.bind_key("n", lambda _: self.go_to(self.index + 1), overwrite=True)
        self.viewer.bind_key("b", lambda _: self.go_to(self.index - 1), overwrite=True)
        self.viewer.bind_key("Control-s", lambda _: self.save(), overwrite=True)
        QApplication.instance().aboutToQuit.connect(self._save_if_changed)
        self.go_to(self.names.index(start))

    @staticmethod
    def _annotation_path(name: str) -> Path:
        return ANNOTATION_DIR / f"{name}.csv"

    def _build_panel(self) -> None:
        self.plate_box = QComboBox()
        self.plate_box.activated.connect(self.go_to)
        previous, following, save = QPushButton("< Previous"), QPushButton("Next >"), QPushButton("Save")
        previous.clicked.connect(lambda: self.go_to(self.index - 1))
        following.clicked.connect(lambda: self.go_to(self.index + 1))
        save.clicked.connect(self.save)
        buttons = QHBoxLayout()
        for button in (previous, save, following):
            buttons.addWidget(button)
        self.counts = QLabel()
        help_text = QLabel(HELP)
        help_text.setWordWrap(True)
        layout = QVBoxLayout()
        layout.addWidget(self.plate_box)
        layout.addLayout(buttons)
        layout.addWidget(self.counts)
        layout.addWidget(help_text)
        layout.addStretch()
        panel = QWidget()
        panel.setLayout(layout)
        panel.setMaximumWidth(360)
        self.viewer.window.add_dock_widget(panel, name="Plates", area="right")

    def _refresh_panel(self) -> None:
        self.plate_box.clear()
        self.plate_box.addItems([("✓ " if self._annotation_path(n).exists() else "   ") + n for n in self.names])
        self.plate_box.setCurrentIndex(self.index)
        self.update_counts()

    def update_counts(self) -> None:
        """Shows the current number of green and red colonies in the side panel."""
        labels = self.points.features["label"]
        n_green, n_red = (labels == "green").sum(), (labels == "red").sum()
        status = "checked" if self._annotation_path(self.names[self.index]).exists() else "not checked yet"
        self.counts.setText(
            f"<b>{self.names[self.index]}</b> ({status})<br>"
            f"Green: {n_green} &nbsp; Red: {n_red} &nbsp; Total: {n_green + n_red}"
        )

    def go_to(self, index: int) -> None:
        """Saves the current plate and shows the plate at position ``index``."""
        if not 0 <= index < len(self.names) or index == self.index:
            return
        if self.points is not None:
            self.save()
        self.index = index
        name = self.names[index]
        plate = load_plate(PLATE_DIR / f"{name}.png")
        inside = plate_mask(plate)
        top = np.percentile(np.maximum(plate.green, plate.red)[inside], 99.9)
        self.viewer.layers.clear()
        for channel, label, colormap in ((plate.green, "cy2 (green)", "green"), (plate.red, "cy3 (red)", "red")):
            # Both channels share the upper limit, so their brightness stays comparable.
            limits = (float(np.median(channel[inside])), float(top))
            self.viewer.add_image(channel, name=label, colormap=colormap, blending="additive", contrast_limits=limits)
        path = self._annotation_path(name)
        colonies = read_colonies(path if path.exists() else PREDICTION_DIR / f"{name}.csv")
        self._add_points(colonies)
        self.viewer.reset_view()
        self.changed = False
        self._refresh_panel()

    def _add_points(self, colonies: pd.DataFrame) -> None:
        features = pd.DataFrame({"label": pd.Categorical(colonies["label"], categories=list(COLORS))})
        self.points = self.viewer.add_points(
            colonies[["y", "x"]].to_numpy(),
            size=2 * colonies["radius"].to_numpy(),
            features=features,
            feature_defaults={"label": "green"},
            border_color="label",
            border_color_cycle=COLORS,
            border_width=0.08,
            face_color="transparent",
            name="colonies",
        )
        self.points.current_size = float(np.median(self.points.size)) if len(colonies) else 12.0
        self.points.mode = "select"
        self.points.events.data.connect(self._on_edit)
        self.points.events.size.connect(self._on_edit)
        self.points.bind_key("g", lambda _: self.set_label("green"), overwrite=True)
        self.points.bind_key("r", lambda _: self.set_label("red"), overwrite=True)
        self.points.bind_key("[", lambda _: self.resize(1 / 1.15), overwrite=True)
        self.points.bind_key("]", lambda _: self.resize(1.15), overwrite=True)

    def _save_if_changed(self) -> None:
        if self.changed:
            self.save()

    def _on_edit(self, event=None) -> None:
        self.changed = True
        self.update_counts()

    def set_label(self, label: str) -> None:
        """Gives the selected colonies (and colonies added from now on) the colour ``label``."""
        selected = list(self.points.selected_data)
        if selected:
            self.points.features.loc[selected, "label"] = label
            self.points.refresh_colors(update_color_mapping=False)
            self._on_edit()
        self.points.feature_defaults["label"] = label

    def resize(self, factor: float) -> None:
        """Multiplies the radius of the selected colonies by ``factor``."""
        selected = list(self.points.selected_data)
        if selected:
            sizes = self.points.size.copy()
            sizes[selected] *= factor
            self.points.size = sizes

    def colonies(self) -> pd.DataFrame:
        """Returns the colonies currently shown, as a colony table."""
        return pd.DataFrame(
            {
                "x": self.points.data[:, 1],
                "y": self.points.data[:, 0],
                "radius": self.points.size / 2,
                "label": self.points.features["label"].astype(str).to_numpy(),
            }
        )

    def save(self) -> None:
        """Saves the current plate's colonies to ``data/annotations/<plate>.csv``."""
        write_colonies(self.colonies(), self._annotation_path(self.names[self.index]))
        self.changed = False
        self._refresh_panel()
        self.viewer.status = f"Saved {self.names[self.index]}"


def run(start: str | None = None) -> None:
    """Opens the annotation app and blocks until it is closed."""
    AnnotationApp(start)
    napari.run()
