"""The screen for working on one plate: the image with its circles, and the side panel."""

from collections.abc import Callable

import numpy as np
from napari.components import ViewerModel
from napari.qt import QtViewer
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from semafor.annotation import Annotation
from semafor.detection import ForegroundSettings, LogSettings, PeakSettings, Settings, coverage, dish_circle, snap_circle, wall_mask
from semafor.project import Project
from semafor.widgets import AMBIGUOUS, GREEN, RED, ParameterRow, RatioHistogram, Section

UNCLASSIFIED = "#ffffff"
COLOURS = {"green": GREEN, "red": RED, "ambiguous": AMBIGUOUS}
ADDED, DELETED = "#2a78d6", "#ff4fd8"
CROWDED_COVERAGE = 0.45
ORIGINAL, NO_BACKGROUND, DETECTION = "Original", "No background", "Detection image"
HELP = """<b>Mouse</b><br>
Wheel: zoom. Drag: pan (in Select mode, hold Space).<br>
Add mode: click adds a circle, right-click deletes one.<br>
Select mode: click or drag a box to select, drag a circle to move it.<br><br>
<b>Keys</b><br>
P / S: Add / Select mode<br>
D: delete the circle under the mouse. Delete: delete selected.<br>
G / R / A: colour selected circles, or set the colour of new ones (press again for automatic).<br>
[ / ]: smaller / larger. V: hide circles.<br>
Ctrl+Z / Ctrl+Shift+Z: undo / redo. Ctrl+S: save.<br>
B / N: previous / next plate."""


def _button(text: str, on_click: Callable, tooltip: str = "") -> QPushButton:
    button = QPushButton(text)
    button.clicked.connect(lambda: on_click())
    button.setToolTip(tooltip)
    button.setFocusPolicy(Qt.NoFocus)  # so that keyboard shortcuts keep working
    return button


class PlateView(QWidget):
    """The napari canvas next to a side panel with all steps of the algorithm.

    Signals:
        back_to_grid: The user wants to return to the grid.
        changed: The state of plate ``str`` may have changed; the grid should update it.
    """

    back_to_grid = Signal()
    changed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.project: Project | None = None
        self.annotation: Annotation | None = None
        self.images = None
        self.name: str | None = None
        self.previous_settings: Settings | None = None
        self.next_label: str | None = None  # colour of new circles; None: automatic
        self.last_radius = 5.0
        self.mode = "add"
        self.ids = np.array([], int)  # row in annotation.circles of each point in the circles layer
        self._dirty = False
        self._updating_layer = False
        self.rows: dict[str, ParameterRow] = {}
        self._cache_timer = QTimer(self, singleShot=True, interval=300, timeout=self.flush)

        self.viewer = ViewerModel(title="semafor")
        self.canvas_widget = QtViewer(self.viewer, show_welcome_screen=False)
        self.canvas = self.canvas_widget.canvas.native
        self._make_layers()
        self.viewer.mouse_drag_callbacks.append(self._on_mouse)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas_widget, 1)
        layout.addWidget(self._make_panel())
        self._make_shortcuts()

    # Layers ----------------------------------------------------------------------------------

    def _make_layers(self) -> None:
        empty = np.zeros((2, 2), np.float32)
        add = self.viewer.add_image
        self.layer_green = add(empty, name="cy2", colormap="green", blending="additive", interpolation2d="linear")
        self.layer_red = add(empty, name="cy3", colormap="red", blending="additive", interpolation2d="linear")
        self.layer_detection = add(empty, name="detection", colormap="gray", blending="additive",
                                   interpolation2d="linear", visible=False)
        no_points = np.empty((0, 2))
        self.layer_wall = self.viewer.add_points(no_points, name="wall", face_color="transparent", border_color="white",
                                                 border_width=1.0, border_width_is_relative=False, opacity=0.5)
        self.layer_deleted = self.viewer.add_points(no_points, name="deleted", symbol="x", size=7, face_color=DELETED,
                                                    border_color=DELETED, visible=False)
        self.layer_added = self.viewer.add_points(no_points, name="added", face_color="transparent", border_color=ADDED,
                                                  border_width=1.5, border_width_is_relative=False, visible=False)
        self.layer_circles = self.viewer.add_points(no_points, name="circles", face_color="transparent",
                                                    border_color=UNCLASSIFIED, border_width=0.8,
                                                    border_width_is_relative=False)
        self.layer_circles.events.data.connect(self._on_layer_data)
        self.viewer.layers.selection.active = self.layer_circles

    def _show_images(self) -> None:
        """Puts the images for the current view into the image layers."""
        settings = self.annotation.settings
        plate = self.images.plate
        clean_green, clean_red, detection = self.images.clean(int(settings.background_size))
        inside = wall_mask(detection.shape, settings.wall)
        view = self.view_box.currentText()
        green, red = (plate.green, plate.red) if view == ORIGINAL else (clean_green, clean_red)
        top = float(np.percentile(np.maximum(green, red)[inside], 99.9)) / self.rows["brightness"].value()
        top = max(top, 1.0)
        for layer, image in ((self.layer_green, green), (self.layer_red, red)):
            low = float(np.median(image[inside])) if view == ORIGINAL else 0.0
            layer.data = image
            layer.contrast_limits_range = (0.0, 255.0)
            layer.contrast_limits = (low, max(top, low + 1.0))
        self.layer_detection.data = detection
        self.layer_detection.contrast_limits_range = (0.0, 255.0)
        self.layer_detection.contrast_limits = (0.0, top)
        self._apply_visibility()

    def _on_circle_filter(self) -> None:
        if self.annotation is not None:
            self._show_circles()

    def _apply_visibility(self) -> None:
        detection = self.view_box.currentText() == DETECTION
        self.layer_green.visible = not detection and self.show["cy2"].isChecked()
        self.layer_red.visible = not detection and self.show["cy3"].isChecked()
        self.layer_detection.visible = detection
        self.layer_circles.visible = self.show["circles"].isChecked()
        self.layer_wall.visible = self.show["wall"].isChecked()
        self.layer_added.visible = self.show["added"].isChecked()
        self.layer_deleted.visible = self.show["deleted"].isChecked()

    def _show_wall(self) -> None:
        x, y, radius = self.annotation.settings.wall
        inner = (1 - self.annotation.settings.plate_margin) * radius
        self.layer_wall.data = np.array([[y, x], [y, x]])
        self.layer_wall.size = np.array([2 * radius, 2 * inner])

    def _show_circles(self) -> None:
        """Draws the circles of the annotation. The annotation is always the source of truth."""
        selected = {int(self.ids[i]) for i in self.layer_circles.selected_data if i < len(self.ids)}
        circles = self.annotation.circles
        shown_rows = self._shown_rows()
        self.ids = np.flatnonzero(shown_rows)
        shown = circles.iloc[self.ids]
        self._updating_layer = True
        layer = self.layer_circles
        layer.selected_data = set()
        layer.data = shown[["y", "x"]].to_numpy(dtype=float).reshape(-1, 2)
        if len(shown):
            layer.size = 2 * shown["radius"].to_numpy(dtype=float)
            layer.border_color = [COLOURS.get(label, UNCLASSIFIED) for label in shown["label"]]
            layer.selected_data = {i for i, row in enumerate(self.ids) if int(row) in selected}
        self._updating_layer = False
        manual = circles[shown_rows & (circles["source"] == "manual").to_numpy()]
        self.layer_added.data = manual[["y", "x"]].to_numpy(dtype=float).reshape(-1, 2)
        if len(manual):
            self.layer_added.size = 2 * manual["radius"].to_numpy(dtype=float) + 3
        self.layer_deleted.data = self.annotation.deleted[["y", "x"]].to_numpy(dtype=float).reshape(-1, 2)
        self._show_counts()

    def _shown_rows(self) -> np.ndarray:
        """Tells for each circle if it is drawn. The filter only affects the display, not the counts."""
        labels = self.annotation.circles["label"]
        choice = self.circle_filter.currentData()
        if choice == "all":
            return self.annotation.visible()
        matches = labels.isna() if choice == "none" else labels == choice
        return self.annotation.visible() & matches.to_numpy()

    def _show_counts(self) -> None:
        counts = self.annotation.counts()
        text = (f"<span style='color:{GREEN}'>Green {counts['green']}</span> &nbsp; "
                f"<span style='color:{RED}'>Red {counts['red']}</span> &nbsp; "
                f"<span style='color:{AMBIGUOUS}'>Ambiguous {counts['ambiguous']}</span><br>"
                f"<b>Total {counts['total']}</b>")
        if counts["unclassified"]:
            text += f" &nbsp; (no colour yet: {counts['unclassified']})"
        hidden = len(self.annotation.circles) - counts["total"]
        if hidden:
            text += f" &nbsp; (hidden as faint: {hidden})"
        if self.circle_filter.currentData() != "all":
            text += f"<br><span style='color:{AMBIGUOUS}'>Showing: {self.circle_filter.currentText().lower()}</span>"
        self.counts_label.setText(text)
        self.histogram.set_data(self.annotation.circles["log_ratio"].to_numpy(dtype=float)[self.annotation.visible()],
                                self.annotation.settings.t_green, self.annotation.settings.t_red)

    # Side panel ------------------------------------------------------------------------------

    def _make_panel(self) -> QWidget:
        self.title = QLabel()
        self.counts_label = QLabel()
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color: #b5b5b0;")

        navigation = QHBoxLayout()
        navigation.addWidget(_button("< Grid", self._go_back))
        navigation.addWidget(self.title, 1)
        navigation.addWidget(_button("Previous", lambda: self.go(-1), "Previous plate (B)"))
        navigation.addWidget(_button("Next", lambda: self.go(1), "Next plate (N)"))

        sections = QVBoxLayout()
        sections.setSpacing(6)
        sections.addWidget(self._make_tools_section())
        sections.addWidget(self._make_view_section())
        sections.addWidget(self._make_preparation_section())
        sections.addWidget(self._make_detect_section())
        sections.addWidget(self._make_classify_section())
        sections.addWidget(self._make_help_section())
        sections.addStretch()
        content = QWidget()
        content.setLayout(sections)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(content)

        self.flag_button = QPushButton("Flag")
        self.flag_button.setCheckable(True)
        self.flag_button.setFocusPolicy(Qt.NoFocus)
        self.flag_button.setToolTip("Mark this plate as not reliably countable, for example because of smears.")
        self.flag_button.toggled.connect(self._on_flag)
        reset = QPushButton("Reset")
        reset.setFocusPolicy(Qt.NoFocus)
        menu = QMenu(reset)
        menu.addAction("Revert to last saved", self.revert_to_saved)
        menu.addAction("Start from scratch", self.start_from_scratch)
        reset.setMenu(menu)
        bottom = QHBoxLayout()
        bottom.addWidget(_button("Save", self.save, "Write the official annotation (Ctrl+S)"), 2)
        bottom.addWidget(self.flag_button, 1)
        bottom.addWidget(reset, 1)
        self.coverage_label = QLabel()
        self.coverage_label.setWordWrap(True)

        layout = QVBoxLayout()
        layout.addLayout(navigation)
        layout.addWidget(self.counts_label)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.message)
        layout.addWidget(self.coverage_label)
        layout.addLayout(bottom)
        panel = QWidget()
        panel.setLayout(layout)
        panel.setFixedWidth(430)
        return panel

    def _make_tools_section(self) -> QWidget:
        section = Section("Tools")
        self.mode_buttons = {"add": QRadioButton("Add (P)"), "select": QRadioButton("Select (S)")}
        group = QButtonGroup(self)
        row = QHBoxLayout()
        for mode, button in self.mode_buttons.items():
            button.setFocusPolicy(Qt.NoFocus)
            button.clicked.connect(lambda _checked, m=mode: self.set_mode(m))
            group.addButton(button)
            row.addWidget(button)
        self.mode_buttons["add"].setChecked(True)
        self.snap_box = QCheckBox("Snap new circles to colonies")
        self.snap_box.setChecked(True)
        self.snap_box.setFocusPolicy(Qt.NoFocus)
        self.next_label_text = QLabel("New circles: automatic colour")
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        section.add(holder)
        section.add(self.snap_box)
        section.add(self.next_label_text)
        return section

    def _make_view_section(self) -> QWidget:
        section = Section("View")
        self.view_box = QComboBox()
        self.view_box.addItems([ORIGINAL, NO_BACKGROUND, DETECTION])
        self.view_box.setFocusPolicy(Qt.NoFocus)
        self.view_box.setToolTip("Which image to show. 'Detection image' is what LoG and Foreground work on.")
        self.view_box.currentIndexChanged.connect(lambda _: self._show_images())
        section.add(self.view_box)
        self.circle_filter = QComboBox()
        for text, value in (("All circles", "all"), ("Only green circles", "green"), ("Only red circles", "red"),
                            ("Only ambiguous circles", "ambiguous"), ("Only circles without a colour", "none")):
            self.circle_filter.addItem(text, value)
        self.circle_filter.setFocusPolicy(Qt.NoFocus)
        self.circle_filter.setToolTip("Which circles to draw. Only the display changes: counts and saving include all.")
        self.circle_filter.currentIndexChanged.connect(self._on_circle_filter)
        section.add(self.circle_filter)
        self.rows["brightness"] = section.add(ParameterRow(
            "Brightness", 0.2, 5.0, 0.1, "Display only: it does not change any results.", lambda _: self._show_images()))
        self.rows["brightness"].set_value(1.0)
        self.show = {}
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        tips = {"added": "Show manually added or changed circles with a blue ring.",
                "deleted": "Show manually deleted circles as pink crosses."}
        choices = (("cy2", True), ("cy3", True), ("wall", True), ("circles", True), ("added", False), ("deleted", False))
        for index, (name, checked) in enumerate(choices):
            box = QCheckBox(name)
            box.setChecked(checked)
            box.setToolTip(tips.get(name, ""))
            box.setFocusPolicy(Qt.NoFocus)
            box.toggled.connect(lambda _: self._apply_visibility())
            self.show[name] = box
            grid.addWidget(box, index // 3, index % 3)
        holder = QWidget()
        holder.setLayout(grid)
        section.add(holder)
        return section

    def _parameter(self, section: Section, key: str, label: str, minimum: float, maximum: float, step: float,
                   tooltip: str, set_value: Callable[[Settings, float], None]) -> ParameterRow:
        def on_change(value: float) -> None:
            set_value(self.annotation.settings, value)
            self._mark_dirty()

        self.rows[key] = section.add(ParameterRow(label, minimum, maximum, step, tooltip, on_change))
        return self.rows[key]

    def _make_preparation_section(self) -> QWidget:
        section = Section("Image preparation (advanced)", expanded=False)
        param = self._parameter

        def set_shift(index: int) -> Callable:
            def apply(settings: Settings, value: float) -> None:
                shift = list(settings.shift)
                shift[index] = value
                settings.shift = tuple(shift)
                self._reload_images()
            return apply

        def set_wall(index: int) -> Callable:
            def apply(settings: Settings, value: float) -> None:
                wall = list(settings.wall)
                wall[index] = value
                settings.wall = tuple(wall)
                self._show_wall()
                self.message.setText("The wall changed. Run Detect to use it.")
            return apply

        def set_background(settings: Settings, value: float) -> None:
            settings.background_size = int(value)
            self._show_images()
            self.message.setText("The background changed. Run Detect and Classify to use it.")

        def set_margin(settings: Settings, value: float) -> None:
            settings.plate_margin = value
            self._show_wall()

        tip = "Correct this only if cy2 and cy3 visibly do not overlap. Run Detect afterwards."
        param(section, "shift_x", "cy3 shift x", -200, 200, 0.5, tip, set_shift(0))
        param(section, "shift_y", "cy3 shift y", -200, 200, 0.5, tip, set_shift(1))
        param(section, "background_size", "Background size", 11, 101, 2,
              "Disc used to estimate the agar glow (px). Must be larger than the largest colony.", set_background)
        tip = "Inner wall of the dish; correct it if the white circle is in the wrong place."
        param(section, "wall_x", "Wall x", 0, 3000, 1, tip, set_wall(0))
        param(section, "wall_y", "Wall y", 0, 3000, 1, tip, set_wall(1))
        param(section, "wall_radius", "Wall radius", 50, 3000, 1, tip, set_wall(2))
        section.add(_button("Fit the wall again", self._fit_wall))
        param(section, "plate_margin", "Wall margin", 0, 0.1, 0.005,
              "Circles this close to the wall are ignored, as a fraction of its radius. Removes reflections.", set_margin)
        return section

    def _make_detect_section(self) -> QWidget:
        section = Section("1. Detect")
        self.method_box = QComboBox()
        self.method_box.addItem("LoG: most plates", "log")
        self.method_box.addItem("Foreground: big colonies, chains", "foreground")
        self.method_box.addItem("Peaks: touching colonies", "peaks")
        self.method_box.setFocusPolicy(Qt.NoFocus)
        self.method_box.setToolTip("LoG looks for round bright blobs. Foreground splits bright areas by their shape. "
                                   "Peaks sharpens each colour and finds its brightest points.")
        self.method_box.activated.connect(self._on_method)
        section.add(self.method_box)
        self.method_pages = QStackedWidget()
        section.add(self.method_pages)

        log_page, foreground_page, peaks_page = Section("LoG settings"), Section("Foreground settings"), Section("Peaks settings")
        param = self._parameter

        def log_setter(key: str, kind: type = float) -> Callable:
            return lambda settings, value: setattr(settings.log, key, kind(value))

        def foreground_setter(key: str, kind: type = float) -> Callable:
            return lambda settings, value: setattr(settings.foreground, key, kind(value))

        def peaks_setter(key: str) -> Callable:
            return lambda settings, value: setattr(settings.peaks, key, float(value))

        param(log_page, "log.threshold", "Sensitivity", 1, 50, 0.5,
              "Lower finds fainter colonies and more false ones.", log_setter("threshold"))
        param(log_page, "log.min_radius", "Smallest radius", 1, 10, 0.5, "Smallest colony searched for (px).",
              log_setter("min_radius"))
        param(log_page, "log.max_radius", "Largest radius", 3, 30, 0.5,
              "Largest colony searched for (px). Too large: one circle around a cluster. "
              "Too small: several circles on one big colony.", log_setter("max_radius"))
        advanced = log_page.add(Section("Advanced", expanded=False))
        param(advanced, "log.overlap", "Overlap", 0, 1, 0.05,
              "If two circles overlap more than this, the smaller one is dropped.", log_setter("overlap"))
        param(advanced, "log.num_sigma", "Sizes tried", 5, 20, 1,
              "How many sizes are tried between the smallest and largest radius.", log_setter("num_sigma", int))

        param(foreground_page, "foreground.min_brightness", "Min brightness", 1, 50, 0.5,
              "How bright a pixel must be to count as colony (above background).", foreground_setter("min_brightness"))
        param(foreground_page, "foreground.local_contrast", "Local contrast", 0.3, 0.95, 0.05,
              "Higher separates touching colonies better, but shrinks circles and loses faint neighbours.",
              foreground_setter("local_contrast"))
        param(foreground_page, "foreground.split", "Split", 0, 3, 0.05,
              "Lower splits bright areas into parts more readily.", foreground_setter("split"))
        advanced = foreground_page.add(Section("Advanced", expanded=False))
        param(advanced, "foreground.local_window", "Local window", 5, 51, 2,
              "Area (px) in which the local brightest pixel is searched.", foreground_setter("local_window", int))
        param(advanced, "foreground.min_area", "Min area", 4, 100, 1, "Smaller regions (px) are ignored.",
              foreground_setter("min_area", int))
        param(peaks_page, "peaks.colony_size", "Colony size", 1, 6, 0.25,
              "The most important setting. Raise it until big colonies get one circle. "
              "Too low: several circles on one colony. Too high: touching colonies merge.", peaks_setter("colony_size"))
        param(peaks_page, "peaks.separation", "Separation", 0.01, 1, 0.01,
              "How clear the dip between two colonies must be, as a fraction of their brightness. "
              "Lower splits more readily.", peaks_setter("separation"))
        param(peaks_page, "peaks.threshold", "Sensitivity", 1, 50, 0.5,
              "Lower finds fainter colonies and more false ones.", peaks_setter("threshold"))
        advanced = peaks_page.add(Section("Advanced", expanded=False))
        param(advanced, "peaks.min_distance", "Min distance", 1, 20, 0.5,
              "Of two circles closer than this (px), only the brighter one stays.", peaks_setter("min_distance"))
        param(advanced, "peaks.bleed_through", "Bleed-through", 0, 1, 0.05,
              "A point is ignored if its colour is below this fraction of the other colour there.",
              peaks_setter("bleed_through"))
        self.method_pages.addWidget(log_page)
        self.method_pages.addWidget(foreground_page)
        self.method_pages.addWidget(peaks_page)

        def set_min_signal(settings: Settings, value: float) -> None:
            settings.min_signal = value
            self._show_circles()

        param(section, "min_signal", "Hide fainter than", 0, 255, 1,
              "Hides the algorithm's circles dimmer than this, immediately. Circles you added always stay.",
              set_min_signal)
        section.add(_button("Detect", self.detect, "Find circles with these settings. Your edits are kept."))
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(_button("Defaults", self._detect_defaults, "Reset the settings of this section"))
        buttons.addWidget(_button("Copy previous plate", self._use_previous, "Use the settings of the plate opened before"))
        holder = QWidget()
        holder.setLayout(buttons)
        section.add(holder)
        return section

    def _make_classify_section(self) -> QWidget:
        section = Section("2. Classify")
        self.histogram = RatioHistogram(self._set_thresholds_from_histogram)
        self.histogram.setToolTip("Drag the lines. A plate with one strain has one peak: do not split it.")
        section.add(self.histogram)

        def threshold_setter(green: bool) -> Callable:
            def apply(settings: Settings, value: float) -> None:
                if green:
                    settings.t_green = min(value, settings.t_red)
                else:
                    settings.t_red = max(value, settings.t_green)
                self._thresholds_changed()
            return apply

        tip = "A plate with one strain has one histogram peak: do not move this to split it."
        self._parameter(section, "t_green", "Green below", -3, 3, 0.01, tip, threshold_setter(True))
        self._parameter(section, "t_red", "Red above", -3, 3, 0.01, tip, threshold_setter(False))
        advanced = section.add(Section("Advanced", expanded=False))

        def set_fraction(settings: Settings, value: float) -> None:
            settings.disc_fraction = value
            self.message.setText("The measured area changed. Run Classify to use it.")

        self._parameter(advanced, "disc_fraction", "Measured part", 0.3, 1, 0.05,
                        "Part of each radius in which the colour is measured.", set_fraction)
        section.add(_button("Classify", self.classify, "Colour all circles. Colours you set by hand are kept."))
        section.add(_button("Defaults", self._classify_defaults, "Reset the settings of this section"))
        return section

    def _make_help_section(self) -> QWidget:
        section = Section("Help", expanded=False)
        text = QLabel(HELP)
        text.setWordWrap(True)
        section.add(text)
        return section

    def _make_shortcuts(self) -> None:
        actions = {
            "P": lambda: self.set_mode("add"),
            "S": lambda: self.set_mode("select"),
            "D": self.delete_under_mouse,
            "Delete": self.delete_selected,
            "Backspace": self.delete_selected,
            "G": lambda: self.set_label("green"),
            "R": lambda: self.set_label("red"),
            "A": lambda: self.set_label("ambiguous"),
            "[": lambda: self.resize_selected(1 / 1.15),
            "]": lambda: self.resize_selected(1.15),
            "V": self.show["circles"].toggle,
            "Ctrl+Z": self.undo,
            "Ctrl+Shift+Z": self.redo,
            "Ctrl+S": self.save,
            "N": lambda: self.go(1),
            "B": lambda: self.go(-1),
        }
        for key, action in actions.items():
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

    # Opening and closing plates --------------------------------------------------------------

    def set_project(self, project: Project) -> None:
        """Continues with other folders."""
        self.flush()
        self.project, self.annotation, self.name, self.previous_settings = project, None, None, None

    def open(self, name: str) -> None:
        """Shows a plate, from its working copy, else its annotation, else with no circles."""
        self.flush()
        if self.annotation is not None:
            self.previous_settings = self.annotation.settings
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.name = name
            self.annotation = self.project.load_annotation(name)
            self._load_images()
            self.next_label = None
            self.set_mode("add")
            self.title.setText(f"<b>{name}</b>")
            self.message.setText("")
            self._show_settings()
            self._show_images()
            self._show_wall()
            self._show_circles()
            self.viewer.reset_view()
            self._show_coverage()
            self._show_flag()
        finally:
            QApplication.restoreOverrideCursor()
        self.canvas.setFocus()

    def _load_images(self) -> None:
        """Loads the images and fills in what depends on them."""
        settings = self.annotation.settings
        self.images, settings.shift = self.project.load_images(self.name, settings.shift)
        if settings.wall is None:
            settings.wall = tuple(float(value) for value in dish_circle(self.images.plate))
        _, _, detection = self.images.clean(int(settings.background_size))
        self.annotation.coverage = coverage(detection, wall_mask(detection.shape, settings.wall, settings.plate_margin))

    def _reload_images(self) -> None:
        self.images, _ = self.project.load_images(self.name, self.annotation.settings.shift)
        self._show_images()
        self.message.setText("The channels moved. Run Detect to use this.")

    def _show_settings(self) -> None:
        """Puts the plate's settings into the side panel."""
        settings = self.annotation.settings
        values = {
            "shift_x": settings.shift[0], "shift_y": settings.shift[1],
            "background_size": settings.background_size, "plate_margin": settings.plate_margin,
            "wall_x": settings.wall[0], "wall_y": settings.wall[1], "wall_radius": settings.wall[2],
            "min_signal": settings.min_signal, "t_green": settings.t_green, "t_red": settings.t_red,
            "disc_fraction": settings.disc_fraction,
        }
        for prefix, group in (("log", settings.log), ("foreground", settings.foreground), ("peaks", settings.peaks)):
            values.update({f"{prefix}.{key}": value for key, value in vars(group).items()})
        for key, value in values.items():
            self.rows[key].set_value(value)
        index = self.method_box.findData(settings.method)
        self.method_box.setCurrentIndex(index)
        self.method_pages.setCurrentIndex(index)

    def _show_coverage(self) -> None:
        value = self.annotation.coverage or 0.0
        crowded = value >= CROWDED_COVERAGE
        text = f"Coverage {value:.2f}" + (": a crowded plate. Consider flagging it." if crowded else "")
        self.coverage_label.setText(text)
        self.coverage_label.setStyleSheet(f"color: {AMBIGUOUS};" if crowded else "color: #b5b5b0;")

    def _show_flag(self) -> None:
        self.flag_button.blockSignals(True)
        self.flag_button.setChecked(self.annotation.flagged)
        self.flag_button.setText("⚑ Flagged" if self.annotation.flagged else "Flag")
        self.flag_button.blockSignals(False)

    def go(self, step: int) -> None:
        """Opens the previous or next plate."""
        names = self.project.names
        index = names.index(self.name) + step
        if 0 <= index < len(names):
            self.open(names[index])

    def _go_back(self) -> None:
        self.flush()
        self.back_to_grid.emit()

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._cache_timer.start()

    def flush(self) -> None:
        """Writes the working copy if it changed. This never touches the saved annotation."""
        self._cache_timer.stop()
        if self._dirty and self.annotation is not None:
            self.project.write_cache(self.annotation)
            self._dirty = False
            self.changed.emit(self.name)

    # Algorithm steps -------------------------------------------------------------------------

    def detect(self) -> None:
        """Runs detection with the current settings."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.annotation.detect(self.images)
        finally:
            QApplication.restoreOverrideCursor()
        self.circle_filter.setCurrentIndex(0)  # new circles have no colour yet, so a colour filter would hide them
        self._edited()
        self.message.setText(f"Found {self.annotation.counts()['total']} circles. Fix them if needed, then Classify.")

    def classify(self) -> None:
        """Colours the circles with the current settings."""
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.annotation.classify(self.images)
        finally:
            QApplication.restoreOverrideCursor()
        self._edited()
        self.message.setText("Coloured. Move the thresholds to change the colours immediately, then Save.")

    def _edited(self) -> None:
        self._show_circles()
        self._mark_dirty()

    def _thresholds_changed(self) -> None:
        self.annotation.apply_thresholds()
        self.rows["t_green"].set_value(self.annotation.settings.t_green)
        self.rows["t_red"].set_value(self.annotation.settings.t_red)
        self._show_circles()
        self._mark_dirty()

    def _set_thresholds_from_histogram(self, t_green: float, t_red: float) -> None:
        self.annotation.settings.t_green, self.annotation.settings.t_red = t_green, t_red
        self._thresholds_changed()

    def _on_method(self, index: int) -> None:
        self.annotation.settings.method = self.method_box.itemData(index)
        self.method_pages.setCurrentIndex(index)
        self._mark_dirty()

    def _fit_wall(self) -> None:
        self.annotation.settings.wall = tuple(float(value) for value in dish_circle(self.images.plate))
        self._show_settings()
        self._show_wall()
        self._mark_dirty()

    def _detect_defaults(self) -> None:
        defaults, settings = Settings(), self.annotation.settings
        settings.method, settings.log, settings.foreground = defaults.method, LogSettings(), ForegroundSettings()
        settings.peaks = PeakSettings()
        settings.min_signal = defaults.min_signal
        self._after_settings_replaced()

    def _classify_defaults(self) -> None:
        defaults, settings = Settings(), self.annotation.settings
        settings.t_green, settings.t_red, settings.disc_fraction = defaults.t_green, defaults.t_red, defaults.disc_fraction
        self.annotation.apply_thresholds()
        self._after_settings_replaced()

    def _use_previous(self) -> None:
        if self.previous_settings is None:
            self.message.setText("No plate was opened before this one.")
            return
        settings = self.annotation.settings
        keep = settings.shift, settings.wall  # these belong to this plate's image
        values = self.previous_settings.to_dict()
        self.annotation.settings = Settings.from_dict(values)
        self.annotation.settings.shift, self.annotation.settings.wall = keep
        self.annotation.apply_thresholds()
        self._after_settings_replaced()
        self._show_images()
        self.message.setText("Copied the previous plate's settings. Run Detect to use them.")

    def _after_settings_replaced(self) -> None:
        self._show_settings()
        self._show_wall()
        self._show_circles()
        self._mark_dirty()

    # Saving and resetting --------------------------------------------------------------------

    def save(self) -> None:
        """Writes the official annotation, if every circle has a colour."""
        if not self.annotation.can_save():
            self.message.setText("Some circles have no colour yet. Run Classify before saving.")
            return
        if not len(self.annotation.circles) and not self.annotation.flagged:
            if not self._confirm("This plate has no circles. Save it anyway, with a count of 0?"):
                return
        self.project.save(self.annotation)
        self._dirty = False
        self._cache_timer.stop()
        self.changed.emit(self.name)
        self.message.setText("Saved.")

    def revert_to_saved(self) -> None:
        """Replaces the working copy with the saved annotation."""
        if not self.project.has_saved(self.name):
            self.message.setText("This plate has not been saved yet.")
        elif self._confirm("Replace your current work on this plate with the last saved version?"):
            self.project.remove_cache(self.name)
            self._reopen()

    def start_from_scratch(self) -> None:
        """Clears circles, edits and settings. The saved annotation stays until the next Save."""
        if not self._confirm("Clear all circles, edits and settings of this plate? "
                             "A saved annotation stays until you Save again."):
            return
        if self.project.has_saved(self.name):
            self.project.write_cache(self.project.new_annotation(self.name))  # still differs from the saved one
        else:
            self.project.remove_cache(self.name)
        self._reopen()

    def _reopen(self) -> None:
        self._dirty = False
        self._cache_timer.stop()
        keep = self.previous_settings
        self.annotation = None
        self.open(self.name)
        self.previous_settings = keep
        self.changed.emit(self.name)

    def _confirm(self, question: str) -> bool:
        return QMessageBox.question(self, "semafor", question) == QMessageBox.Yes

    def _on_flag(self, flagged: bool) -> None:
        self.annotation.flagged = flagged
        self._show_flag()
        self._mark_dirty()

    # Editing ---------------------------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """Switches between adding circles (click) and selecting them (click or box)."""
        self.mode = mode
        self.mode_buttons[mode].setChecked(True)
        self.layer_circles.mode = "select" if mode == "select" else "pan_zoom"
        self.viewer.layers.selection.active = self.layer_circles

    def _on_mouse(self, _viewer, event):
        """Tells clicks from drags. A drag is left to napari, which pans."""
        start = np.array(event.pos)
        yield
        dragged = False
        while event.type == "mouse_move":
            dragged = dragged or np.linalg.norm(np.array(event.pos) - start) > 4
            yield
        if not dragged and self.mode == "add" and self.annotation is not None:
            y, x = event.position[-2:]
            if event.button == 1:
                self._add_circle(float(x), float(y))
            elif event.button == 2:
                self._delete_near(float(x), float(y))

    def _add_circle(self, x: float, y: float) -> None:
        if self.snap_box.isChecked():
            _, _, detection = self.images.clean(int(self.annotation.settings.background_size))
            x, y, radius = snap_circle(detection, x, y, self.last_radius)
        else:
            radius = self.last_radius
        self.last_radius = radius
        self.annotation.add(x, y, radius, self.images, self.next_label)
        self._edited()
        if len(self.annotation.circles) - 1 not in self.ids:
            self.message.setText(f"Added a circle ({self.annotation.circles['label'].iloc[-1] or 'no colour'}). "
                                 "The current circle filter does not show it.")

    def _delete_near(self, x: float, y: float) -> None:
        if len(self.ids):
            shown = self.annotation.circles.iloc[self.ids]
            distance = np.hypot(shown["x"].to_numpy(dtype=float) - x, shown["y"].to_numpy(dtype=float) - y)
            nearest = int(distance.argmin())
            if distance[nearest] <= max(float(shown["radius"].iloc[nearest]), 3.0):
                self.annotation.delete([int(self.ids[nearest])])
                self._edited()

    def delete_under_mouse(self) -> None:
        """Deletes the circle under the mouse."""
        y, x = self.viewer.cursor.position[-2:]
        self._delete_near(float(x), float(y))

    def _selected_rows(self) -> list[int]:
        return sorted(int(self.ids[i]) for i in self.layer_circles.selected_data if i < len(self.ids))

    def delete_selected(self) -> None:
        """Deletes the selected circles."""
        rows = self._selected_rows()
        if rows:
            self.layer_circles.selected_data = set()
            self.annotation.delete(rows)
            self._edited()

    def set_label(self, label: str) -> None:
        """Colours the selected circles. With none selected, sets the colour of new circles."""
        rows = self._selected_rows()
        if rows:
            self.annotation.set_label(rows, label)
            self._edited()
            return
        self.next_label = None if self.next_label == label else label
        self.next_label_text.setText(f"New circles: {self.next_label or 'automatic colour'}")

    def resize_selected(self, factor: float) -> None:
        """Makes the selected circles larger or smaller."""
        rows = self._selected_rows()
        if rows:
            self.annotation.resize(rows, factor, self.images)
            self._edited()

    def _on_layer_data(self, event) -> None:
        """Takes over positions after a circle was dragged with the mouse in Select mode."""
        if self._updating_layer or event.action != "changed" or self.annotation is None:
            return
        indices = sorted(int(i) for i in event.data_indices)
        if indices and len(self.ids) == len(self.layer_circles.data):
            rows = [int(self.ids[i]) for i in indices]
            self.annotation.move(rows, self.layer_circles.data[indices][:, ::-1], self.images)
            QTimer.singleShot(0, self._edited)  # not while napari is still handling this event

    def undo(self) -> None:
        """Takes back the last change to the circles."""
        if self.annotation.undo():
            self._edited()

    def redo(self) -> None:
        """Repeats the change that was last undone."""
        if self.annotation.redo():
            self._edited()
