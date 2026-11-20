"""The semafor app: pick folders, choose a plate on the grid, work on it. See SPEC.md."""

import sys
import traceback
from pathlib import Path

from napari.qt import get_qapp, get_stylesheet
from qtpy.QtCore import QSettings, Qt, QTimer
from qtpy.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from semafor.grid_view import GridView
from semafor.plate_view import PlateView
from semafor.project import UNSAVED, Project

ABOUT_FOLDERS = """<h2>semafor</h2>
Counts green and red colonies on ChemiDoc plates.<br><br>
<b>Images folder</b>: one sub-folder per imaging session, with a pair of files per plate:<br>
&nbsp;&nbsp;<code>20251204/d1_cy2.tif</code> and <code>20251204/d1_cy3.tif</code><br>
It is only read.<br><br>
<b>Results folder</b>: annotations and counts are written here."""


class StartPage(QWidget):
    """The first screen: choosing the two folders."""

    def __init__(self, on_open) -> None:
        super().__init__()
        self.on_open = on_open
        settings = QSettings("semafor", "semafor")
        self.images = QLineEdit(str(settings.value("images", "")))
        self.results = QLineEdit(str(settings.value("results", "")))
        self.problem = QLabel()
        self.problem.setWordWrap(True)
        self.problem.setStyleSheet("color: #eb6834;")

        form = QFormLayout()
        form.addRow("Images folder", self._path_row(self.images))
        form.addRow("Results folder", self._path_row(self.results))
        open_button = QPushButton("Open")
        open_button.clicked.connect(self.submit)
        text = QLabel(ABOUT_FOLDERS)
        text.setWordWrap(True)

        column = QVBoxLayout()
        column.addStretch()
        column.addWidget(text)
        column.addLayout(form)
        column.addWidget(self.problem)
        column.addWidget(open_button)
        column.addStretch()
        holder = QWidget()
        holder.setLayout(column)
        holder.setMaximumWidth(700)
        layout = QHBoxLayout(self)
        layout.addWidget(holder, alignment=Qt.AlignCenter)

    def _path_row(self, line: QLineEdit) -> QWidget:
        browse = QPushButton("Browse...")
        browse.clicked.connect(lambda: self._browse(line))
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line, 1)
        row.addWidget(browse)
        holder = QWidget()
        holder.setLayout(row)
        return holder

    def _browse(self, line: QLineEdit) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder", line.text())
        if folder:
            line.setText(folder)

    def submit(self) -> None:
        """Checks the folders and opens them."""
        images, results = self.images.text().strip(), self.results.text().strip()
        if not images or not Path(images).is_dir():
            self.problem.setText("Please choose an existing images folder.")
        elif not results:
            self.problem.setText("Please choose a results folder.")
        elif not Project(Path(images), Path(results)).pairs:
            self.problem.setText("No cy2/cy3 image pairs were found in the images folder.")
        else:
            settings = QSettings("semafor", "semafor")
            settings.setValue("images", images)
            settings.setValue("results", results)
            self.on_open(Path(images), Path(results))


class MainWindow(QMainWindow):
    """One window with three screens: folders, grid and plate."""

    def __init__(self, images: Path | None = None, results: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("semafor")
        self.setStyleSheet(get_stylesheet("dark"))
        self.resize(1500, 950)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.start_page = StartPage(self.open_project)
        self.stack.addWidget(self.start_page)
        self.project: Project | None = None
        self.grid: GridView | None = None
        # One canvas for the app's whole lifetime: OpenGL can fail with several in a process, and
        # adding one to an open window makes Qt rebuild the window.
        self.plate = PlateView()
        self.stack.addWidget(self.plate)
        self.plate.back_to_grid.connect(self.show_grid)
        self.stack.setCurrentWidget(self.start_page)
        if images is not None and results is not None:
            self.open_project(images, results)

    def open_project(self, images: Path, results: Path) -> None:
        """Shows the grid of the given folders."""
        self._close_project()
        self.project = Project(images, results)
        self.plate.set_project(self.project)
        self.grid = GridView(self.project)
        self.stack.addWidget(self.grid)
        self.grid.plate_chosen.connect(self.open_plate)
        self.grid.change_folders.connect(self.change_folders)
        self.plate.changed.connect(self.grid.refresh)
        self.stack.setCurrentWidget(self.grid)

    def open_plate(self, name: str) -> None:
        """Shows one plate."""
        try:
            self.plate.open(name)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "semafor", f"Could not open {name}:\n{error}")
            return
        self.stack.setCurrentWidget(self.plate)
        self.plate.canvas.setFocus()
        QTimer.singleShot(0, self.plate.viewer.reset_view)  # once the canvas has its final size

    def show_grid(self) -> None:
        """Returns to the grid."""
        self.stack.setCurrentWidget(self.grid)

    def change_folders(self) -> None:
        """Returns to the first screen."""
        self._close_project()
        self.stack.setCurrentWidget(self.start_page)

    def _close_project(self) -> None:
        if self.grid is not None:
            self.plate.flush()
            self.plate.changed.disconnect(self.grid.refresh)
            self.stack.removeWidget(self.grid)
            self.grid.deleteLater()
            self.grid = None

    def _remind_of_unsaved_work(self) -> None:
        if self.grid is not None:
            self.plate.flush()
            unsaved = sum(self.project.status(name).state == UNSAVED for name in self.project.names)
            if unsaved:
                QMessageBox.information(self, "semafor", f"{unsaved} plate(s) have unsaved work. "
                                                         "It is kept, and will be here next time.")

    def closeEvent(self, event) -> None:
        """Keeps all work in the cache, and reminds the user of what is not saved yet."""
        self._remind_of_unsaved_work()
        self.plate.canvas_widget.close()
        super().closeEvent(event)


def _show_error(kind: type, error: BaseException, trace) -> None:
    """Shows unexpected errors. Without this hook, PyQt closes the app, losing recent edits."""
    traceback.print_exception(kind, error, trace)
    QMessageBox.critical(None, "semafor", f"Something went wrong, but your saved work is safe.\n\n{kind.__name__}: {error}")


def run(images: Path | None = None, results: Path | None = None) -> None:
    """Opens the app and blocks until it is closed.

    Args:
        images: Images folder. By default it is asked for on the first screen.
        results: Results folder. By default it is asked for on the first screen.
    """
    application = get_qapp()
    sys.excepthook = _show_error
    window = MainWindow(images, results)
    window.show()
    application.exec()
