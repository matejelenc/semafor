"""The screen with all plates, grouped by imaging session."""

from itertools import groupby

from qtpy.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from qtpy.QtGui import QPixmap
from qtpy.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from semafor.project import NOT_STARTED, SAVED, THUMBNAIL_SIZE, UNSAVED, Project
from semafor.widgets import AMBIGUOUS, GREEN, RED

STATE_TEXT = {NOT_STARTED: "not started", UNSAVED: "● unsaved", SAVED: "✓ saved"}
STATE_COLOUR = {NOT_STARTED: "#8a8a86", UNSAVED: AMBIGUOUS, SAVED: GREEN}
TILE_WIDTH = THUMBNAIL_SIZE + 12


class _Signals(QObject):
    done = Signal(str, str)
    failed = Signal(str, str)


class _ThumbnailJob(QRunnable):
    """Prepares one plate's thumbnail in the background, aligning the plate if needed."""

    def __init__(self, project: Project, name: str, signals: _Signals) -> None:
        super().__init__()
        self.project, self.name, self.signals = project, name, signals

    def run(self) -> None:
        try:
            self.signals.done.emit(self.name, str(self.project.thumbnail(self.name)))
        except (OSError, ValueError) as error:
            self.signals.failed.emit(self.name, str(error))


class _Tile(QFrame):
    """One plate in the grid. Clicking it opens the plate."""

    clicked = Signal(str)

    def __init__(self, name: str, short_name: str) -> None:
        super().__init__()
        self.name = name
        self.setFixedWidth(TILE_WIDTH)
        self.setCursor(Qt.PointingHandCursor)
        self.setFrameShape(QFrame.StyledPanel)
        self.setToolTip(name)
        self.picture = QLabel("preparing...")
        self.picture.setFixedSize(THUMBNAIL_SIZE, THUMBNAIL_SIZE)
        self.picture.setAlignment(Qt.AlignCenter)
        self.title = QLabel()
        self.short_name = short_name
        self.counts = QLabel()
        self.counts.setTextFormat(Qt.RichText)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(2)
        layout.addWidget(self.picture)
        layout.addWidget(self.title)
        layout.addWidget(self.counts)
        layout.addStretch()

    def mouseReleaseEvent(self, event) -> None:
        if self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.name)

    def set_picture(self, path: str) -> None:
        self.picture.setPixmap(QPixmap(path))

    def set_status(self, status) -> None:
        flag = " ⚑" if status.flagged else ""
        colour = STATE_COLOUR[status.state]
        self.title.setText(f"<b>{self.short_name}</b>{flag} &nbsp; <span style='color:{colour}'>{STATE_TEXT[status.state]}</span>")
        if status.counts:
            c = status.counts
            self.counts.setText(f"<span style='color:{GREEN}'>G {c['green']}</span> &nbsp; "
                                f"<span style='color:{RED}'>R {c['red']}</span> &nbsp; "
                                f"<span style='color:{AMBIGUOUS}'>A {c['ambiguous']}</span> &nbsp; Total {c['total']}")
        else:
            self.counts.setText("&nbsp;")


class GridView(QWidget):
    """All plates with their state and counts.

    Signals:
        plate_chosen: The user clicked plate ``str``.
        change_folders: The user wants to pick other folders.
    """

    plate_chosen = Signal(str)
    change_folders = Signal()

    def __init__(self, project: Project) -> None:
        super().__init__()
        self.project = project
        self.tiles: dict[str, _Tile] = {}
        self.sections: list[tuple[QGridLayout, list[_Tile]]] = []
        self._columns = 0
        self.summary = QLabel()
        change = QPushButton("Change folders")
        change.clicked.connect(self.change_folders)
        header = QHBoxLayout()
        header.addWidget(self.summary, 1)
        header.addWidget(change)

        content = QWidget()
        body = QVBoxLayout(content)
        for session, names in groupby(project.names, key=project.session):
            names = list(names)
            body.addWidget(QLabel(f"<h3>{session}</h3>"))
            grid = QGridLayout()
            grid.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            grid.setSpacing(8)
            tiles = []
            for name in names:
                tile = _Tile(name, name.removeprefix(f"{session}_"))
                tile.clicked.connect(self.plate_chosen)
                self.tiles[name] = tile
                tiles.append(tile)
            self.sections.append((grid, tiles))
            body.addLayout(grid)
        body.addStretch()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(content)
        layout = QVBoxLayout(self)
        layout.addLayout(header)
        layout.addWidget(self.scroll, 1)

        self.refresh_all()
        self._arrange()
        self._waiting = len(self.tiles)
        self._signals = _Signals()
        self._signals.done.connect(self._thumbnail_done)
        self._signals.failed.connect(self._thumbnail_failed)
        self._show_summary()
        for name in project.names:
            QThreadPool.globalInstance().start(_ThumbnailJob(project, name, self._signals))

    def refresh(self, name: str) -> None:
        """Updates one tile from the results folder."""
        self.tiles[name].set_status(self.project.status(name))
        self._show_summary()

    def refresh_all(self) -> None:
        """Updates all tiles from the results folder."""
        for name, tile in self.tiles.items():
            tile.set_status(self.project.status(name))

    def _show_summary(self) -> None:
        saved = sum(self.project.status(name).state == SAVED for name in self.tiles)
        text = f"<b>{len(self.tiles)} plates</b>, {saved} saved. &nbsp; Results: {self.project.results_dir}"
        if getattr(self, "_waiting", 0):
            text += f" &nbsp; (preparing images: {self._waiting} left)"
        if self.project.unpaired:
            text += f"<br><span style='color:{AMBIGUOUS}'>Skipped, cy2 or cy3 is missing: {', '.join(self.project.unpaired)}</span>"
        self.summary.setText(text)

    def _thumbnail_done(self, name: str, path: str) -> None:
        self.tiles[name].set_picture(path)
        self._one_less()

    def _thumbnail_failed(self, name: str, error: str) -> None:
        self.tiles[name].picture.setText("could not read")
        self.tiles[name].setToolTip(error)
        self._one_less()

    def _one_less(self) -> None:
        self._waiting -= 1
        if self._waiting % 10 == 0:
            self._show_summary()

    def _arrange(self) -> None:
        columns = max(1, (self.width() - 60) // (TILE_WIDTH + 8))
        if columns != self._columns:
            self._columns = columns
            for grid, tiles in self.sections:
                for index, tile in enumerate(tiles):
                    grid.addWidget(tile, index // columns, index % columns)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()
