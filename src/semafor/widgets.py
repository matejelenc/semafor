"""Small reusable pieces of the interface: a parameter row, a fold-out section, a histogram."""

from collections.abc import Callable

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

GREEN, RED, AMBIGUOUS, INK, MUTED = "#1baf7a", "#eb6834", "#e6c229", "#d6d6d6", "#8a8a86"  # colour-blind safe
HISTOGRAM_RANGE = (-2.5, 2.5)


class ParameterRow(QWidget):
    """A label, slider and number box for one number, kept in step with each other."""

    def __init__(self, label: str, minimum: float, maximum: float, step: float, tooltip: str,
                 on_change: Callable[[float], None]) -> None:
        """Makes the row.

        Args:
            label: Name of the parameter.
            minimum: Smallest value.
            maximum: Largest value.
            step: Smallest change.
            tooltip: One-line explanation in plain language.
            on_change: Called with the new value when the user changes it.
        """
        super().__init__()
        self.minimum, self.step, self.on_change = minimum, step, on_change
        self.setToolTip(tooltip)
        self.label = QLabel(label)
        self.label.setFixedWidth(118)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, round((maximum - minimum) / step))
        self.slider.setFocusPolicy(Qt.NoFocus)  # so that keyboard shortcuts keep working
        self.box = QDoubleSpinBox()
        self.box.setRange(minimum, maximum)
        self.box.setSingleStep(step)
        self.box.setDecimals(max(0, -int(np.floor(np.log10(step)))))
        self.box.setKeyboardTracking(False)
        self.box.setFixedWidth(76)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.box)
        self.slider.valueChanged.connect(self._slider_moved)
        self.box.valueChanged.connect(self._box_changed)

    def value(self) -> float:
        """Returns the current value."""
        return self.box.value()

    def set_value(self, value: float) -> None:
        """Shows a value, without telling ``on_change``."""
        for widget in (self.box, self.slider):
            widget.blockSignals(True)
        self.box.setValue(value)
        self.slider.setValue(round((value - self.minimum) / self.step))
        for widget in (self.box, self.slider):
            widget.blockSignals(False)

    def _slider_moved(self, position: int) -> None:
        self.box.blockSignals(True)
        self.box.setValue(self.minimum + position * self.step)
        self.box.blockSignals(False)
        self.on_change(self.box.value())

    def _box_changed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round((value - self.minimum) / self.step))
        self.slider.blockSignals(False)
        self.on_change(value)


class Section(QWidget):
    """A titled part of the side panel that can be folded away."""

    def __init__(self, title: str, expanded: bool = True) -> None:
        super().__init__()
        self.button = QToolButton()
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setChecked(expanded)
        self.button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.button.setStyleSheet("QToolButton { border: none; background: transparent; font-weight: bold; }")
        self.button.setFocusPolicy(Qt.NoFocus)
        self.body = QFrame()
        self.body.setVisible(expanded)
        self.layout_ = QVBoxLayout(self.body)
        self.layout_.setContentsMargins(8, 2, 0, 2)
        self.layout_.setSpacing(4)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.button)
        layout.addWidget(self.body)
        self.button.toggled.connect(self._toggle)

    def add(self, widget: QWidget) -> QWidget:
        """Adds a widget to the section and returns it."""
        self.layout_.addWidget(widget)
        return widget

    def _toggle(self, expanded: bool) -> None:
        self.button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.body.setVisible(expanded)


class RatioHistogram(FigureCanvasQTAgg):
    """Histogram of the plate's colour ratios, with the two thresholds as draggable lines."""

    def __init__(self, on_change: Callable[[float, float], None]) -> None:
        """Makes the histogram.

        Args:
            on_change: Called with (t_green, t_red) while a line is being dragged.
        """
        self.figure_ = Figure(figsize=(3.4, 1.5), layout="constrained", facecolor="#262930")
        super().__init__(self.figure_)
        self.on_change = on_change
        self.axes = self.figure_.add_subplot()
        self.ratios = np.array([])
        self.t_green, self.t_red = -0.45, 0.0
        self._dragging: str | None = None
        self.setFixedHeight(130)
        self.mpl_connect("button_press_event", self._press)
        self.mpl_connect("motion_notify_event", self._move)
        self.mpl_connect("button_release_event", self._release)
        self.redraw()

    def set_data(self, ratios: np.ndarray, t_green: float, t_red: float) -> None:
        """Shows new ratios and thresholds."""
        self.ratios = ratios[np.isfinite(ratios)]
        self.t_green, self.t_red = t_green, t_red
        self.redraw()

    def redraw(self) -> None:
        """Draws the histogram, coloured by the label each ratio currently gets."""
        axes = self.axes
        axes.clear()
        axes.set_facecolor("#262930")
        edges = np.linspace(*HISTOGRAM_RANGE, 61)
        heights, _ = np.histogram(np.clip(self.ratios, *HISTOGRAM_RANGE), edges)
        centres = (edges[:-1] + edges[1:]) / 2
        colours = np.where(centres < self.t_green, GREEN, np.where(centres > self.t_red, RED, AMBIGUOUS))
        axes.bar(centres, heights, width=edges[1] - edges[0], color=colours)
        axes.axvline(self.t_green, color=INK, linewidth=1.5)
        axes.axvline(self.t_red, color=INK, linewidth=1.5)
        axes.set_xlim(*HISTOGRAM_RANGE)
        axes.set_yticks([])
        axes.set_xlabel("log10(cy3 / cy2)", color=MUTED, fontsize=8)
        axes.tick_params(colors=MUTED, labelsize=8)
        for side, spine in axes.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(MUTED)
        self.draw_idle()

    def _press(self, event) -> None:
        if event.inaxes is not None:
            self._dragging = "green" if abs(event.xdata - self.t_green) < abs(event.xdata - self.t_red) else "red"
            self._move(event)

    def _move(self, event) -> None:
        if self._dragging and event.inaxes is not None:
            if self._dragging == "green":
                self.t_green = min(event.xdata, self.t_red)
            else:
                self.t_red = max(event.xdata, self.t_green)
            self.on_change(round(self.t_green, 2), round(self.t_red, 2))

    def _release(self, _event) -> None:
        self._dragging = None
