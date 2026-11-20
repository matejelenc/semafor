"""Tests that drive the real window with mouse and keyboard.

They need a display. Without a screen, run them with:
    PYOPENGL_PLATFORM=glx QT_QPA_PLATFORM=xcb WAYLAND_DISPLAY= \
        xvfb-run -a -s "-screen 0 1920x1080x24 +extension GLX" uv run pytest tests/test_app.py
"""

import json
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("needs a display", allow_module_level=True)

from napari.qt import get_qapp
from qtpy.QtCore import QPoint, Qt, QThreadPool
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QMessageBox

from semafor.app import MainWindow
from semafor.project import NOT_STARTED, SAVED, UNSAVED

GREEN_COLONIES = [(150, 150), (200, 300), (260, 200)]
RED_COLONIES = [(300, 150), (350, 320)]
PLATES = ["s_d1", "s_d2"]


@pytest.fixture(scope="module")
def main_window():
    """The app's window. Like the real app, all tests share one window and one canvas."""
    patch = pytest.MonkeyPatch()
    patch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)  # question dialogs answer Yes
    patch.setattr(QMessageBox, "information", lambda *_: None)
    get_qapp()
    main = MainWindow()
    main.show()
    main.resize(1400, 950)
    main.activateWindow()  # keyboard shortcuts only work in the active window
    yield main
    main.close()
    patch.undo()


@pytest.fixture
def window(main_window, tmp_path):
    """Opens the app on two synthetic plates."""
    images = tmp_path / "images" / "s"
    images.mkdir(parents=True)
    for prefix in ("d1", "d2"):
        green, red = np.full((500, 500), 20, np.uint8), np.full((500, 500), 20, np.uint8)
        cv2.circle(green, (250, 250), 240, 60, -1)  # the agar, so that the wall can be found
        cv2.circle(red, (250, 250), 240, 60, -1)
        for x, y in GREEN_COLONIES:
            cv2.circle(green, (x, y), 7, 220, -1)
        for x, y in RED_COLONIES:
            cv2.circle(red, (x, y), 7, 220, -1)
        for name, image in (("cy2", green), ("cy3", red)):
            blurred = cv2.GaussianBlur(image, (0, 0), 1.5)
            cv2.imencode(".tif", blurred)[1].tofile(images / f"{prefix}_{name}.tif")
    main_window.open_project(tmp_path / "images", tmp_path / "results")
    wait()
    QThreadPool.globalInstance().waitForDone()
    wait()
    return main_window


def wait(milliseconds: int = 60) -> None:
    QTest.qWait(milliseconds)


def open_plate(window, name: str = "s_d1"):
    window.open_plate(name)
    wait(150)
    return window.plate


def point(view, x: float, y: float) -> QPoint:
    """Returns the canvas position of a plate position."""
    camera = view.viewer.camera
    canvas = view.canvas
    return QPoint(round((x - camera.center[-1]) * camera.zoom + canvas.width() / 2),
                  round((y - camera.center[-2]) * camera.zoom + canvas.height() / 2))


def click(view, x: float, y: float, button=Qt.LeftButton) -> None:
    position = point(view, x, y)
    QTest.mouseMove(view.canvas, position)
    wait(20)
    QTest.mouseClick(view.canvas, button, Qt.NoModifier, position)
    wait()


def drag(view, start: tuple, end: tuple) -> None:
    first, last = point(view, *start), point(view, *end)
    QTest.mouseMove(view.canvas, first)
    wait(20)
    QTest.mousePress(view.canvas, Qt.LeftButton, Qt.NoModifier, first)
    wait(20)
    for fraction in (0.3, 0.7, 1.0):
        QTest.mouseMove(view.canvas, first + (last - first) * fraction)
        wait(20)
    QTest.mouseRelease(view.canvas, Qt.LeftButton, Qt.NoModifier, last)
    wait()


def key(view, name, modifier=Qt.NoModifier) -> None:
    view.canvas.setFocus()
    QTest.keyClick(view.canvas, name, modifier)
    wait()


def saved_file(window, name: str = "s_d1"):
    return window.project.results_dir / "annotations" / f"{name}.json"


def test_browsing_never_creates_files_or_changes_state(window):
    view = open_plate(window)
    key(view, Qt.Key_N)
    key(view, Qt.Key_B)
    view.flush()
    assert not (window.project.results_dir / "cache").exists()
    assert not (window.project.results_dir / "annotations").exists()
    assert window.project.status("s_d1").state == NOT_STARTED


def test_full_workflow(window):
    view = open_plate(window)
    grid_tile = window.grid.tiles["s_d1"]
    assert "not started" in grid_tile.title.text()

    view.detect()
    assert view.annotation.counts() == {"green": 0, "red": 0, "ambiguous": 0, "unclassified": 5, "total": 5}
    assert len(view.layer_circles.data) == 5

    key(view, Qt.Key_S, Qt.ControlModifier)  # refused: no colours yet
    assert not saved_file(window).exists() and "before saving" in view.message.text()

    view.classify()
    assert view.annotation.counts() == {"green": 3, "red": 2, "ambiguous": 0, "unclassified": 0, "total": 5}
    view.flush()
    assert window.project.status("s_d1").state == UNSAVED
    assert not saved_file(window).exists()

    key(view, Qt.Key_S, Qt.ControlModifier)
    assert window.project.status("s_d1").state == SAVED
    wait()
    assert "saved" in grid_tile.title.text() and "G 3" in grid_tile.counts.text()
    counts = (window.project.results_dir / "counts.csv").read_text()
    assert "s_d1,s,3,2,0,5" in counts


def test_official_annotation_changes_only_on_save(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    view.save()
    saved = saved_file(window).read_text()

    click(view, 100, 400)  # add
    click(view, 150, 150, Qt.RightButton)  # delete
    view.rows["t_green"].slider.setValue(view.rows["t_green"].slider.value() + 5)
    view.flush()
    assert saved_file(window).read_text() == saved
    assert window.project.status("s_d1").state == UNSAVED

    key(view, Qt.Key_N)  # work is kept in the cache
    key(view, Qt.Key_B)
    assert view.annotation.counts()["total"] == 5
    assert (view.annotation.circles["source"] == "manual").sum() == 1
    assert saved_file(window).read_text() == saved

    view.save()
    assert saved_file(window).read_text() != saved
    assert window.project.status("s_d1").state == SAVED


def test_work_survives_leaving_without_saving(window, tmp_path):
    view = open_plate(window)
    view.detect()
    click(view, 100, 400)
    window.change_folders()
    assert window.stack.currentWidget() is window.start_page
    window.open_project(tmp_path / "images", tmp_path / "results")
    wait()
    view = open_plate(window)
    assert view.annotation.counts()["total"] == 6
    assert not saved_file(window).exists()


def test_closing_reminds_of_unsaved_work_but_does_not_save_it(window, monkeypatch):
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda _parent, _title, text: messages.append(text))
    view = open_plate(window)
    view.detect()
    window._remind_of_unsaved_work()
    assert messages and messages[0].startswith("1 plate")
    assert not saved_file(window).exists() and window.project.status("s_d1").state == UNSAVED


def test_mouse_add_delete_and_undo(window):
    view = open_plate(window)
    view.detect()
    click(view, 100, 400)
    assert len(view.annotation.circles) == 6
    assert view.annotation.circles["source"].iloc[-1] == "manual"
    click(view, 100, 400, Qt.RightButton)
    assert len(view.annotation.circles) == 5
    key(view, Qt.Key_Z, Qt.ControlModifier)
    assert len(view.annotation.circles) == 6
    key(view, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert len(view.annotation.circles) == 5
    assert len(view.layer_circles.data) == 5


def test_click_snaps_to_a_colony_and_a_drag_only_pans(window):
    view = open_plate(window)
    click(view, 152, 153)
    circle = view.annotation.circles.iloc[0]
    assert np.hypot(circle["x"] - 150, circle["y"] - 150) < 2.5 and circle["radius"] == pytest.approx(7, abs=3)
    before = len(view.annotation.circles)
    centre = np.array(view.viewer.camera.center)
    drag(view, (200, 400), (260, 440))
    assert len(view.annotation.circles) == before
    assert not np.allclose(centre, view.viewer.camera.center)


def test_delete_key_under_the_mouse_and_deleted_stay_deleted(window):
    view = open_plate(window)
    view.detect()
    position = point(view, 300, 150)
    QTest.mouseMove(view.canvas, position)
    wait()
    key(view, Qt.Key_D)
    assert len(view.annotation.circles) == 4 and len(view.annotation.deleted) == 1
    view.detect()
    assert len(view.annotation.circles) == 4
    view.show["deleted"].setChecked(True)
    wait()
    assert view.layer_deleted.visible and len(view.layer_deleted.data) == 1


def test_select_mode_box_delete_recolour_and_resize(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    key(view, Qt.Key_S)
    assert view.mode == "select" and view.layer_circles.mode == "select"
    drag(view, (120, 120), (180, 180))
    assert len(view.layer_circles.selected_data) == 1
    row = view._selected_rows()[0]
    key(view, Qt.Key_A)
    assert view.annotation.circles.loc[row, "label"] == "ambiguous"
    assert view.annotation.circles.loc[row, "label_source"] == "manual"
    radius = view.annotation.circles.loc[row, "radius"]
    key(view, Qt.Key_BracketRight)
    assert view.annotation.circles.loc[row, "radius"] > radius
    assert view.annotation.circles.loc[row, "source"] == "manual"
    assert len(view.layer_circles.selected_data) == 1  # selection survives the redraw
    key(view, Qt.Key_Delete)
    assert len(view.annotation.circles) == 4


def test_select_mode_moves_a_circle_with_the_mouse(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    key(view, Qt.Key_S)
    drag(view, (120, 120), (180, 180))  # select
    row = view._selected_rows()[0]
    drag(view, (150, 150), (300, 150))  # move onto the red colony
    wait(100)
    circle = view.annotation.circles.loc[row]
    assert circle["x"] == pytest.approx(300, abs=8) and circle["y"] == pytest.approx(150, abs=8)
    assert circle["source"] == "manual" and circle["label"] == "red"


def test_next_colour_key_and_toggle(window):
    view = open_plate(window)
    key(view, Qt.Key_R)
    assert "red" in view.next_label_text.text()
    click(view, 100, 400)
    assert view.annotation.circles["label"].iloc[-1] == "red"
    key(view, Qt.Key_R)
    assert "automatic" in view.next_label_text.text()


def test_thresholds_update_colours_immediately_and_settings_are_saved(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    assert view.annotation.counts()["ambiguous"] == 0
    view.rows["t_green"].set_value(-3.0)
    view.rows["t_green"].on_change(-3.0)
    assert view.annotation.counts()["green"] == 0
    view.rows["t_red"].on_change(-4.0)  # may not pass the other threshold
    assert view.annotation.settings.t_red == -3.0
    view.save()
    values = json.loads(saved_file(window).read_text())
    assert values["settings"]["t_green"] == -3.0 and values["settings"]["log"]["threshold"] == 11.0


def test_hide_faint_is_immediate_and_keeps_manual_circles(window):
    view = open_plate(window)
    view.detect()
    click(view, 100, 400)
    view.rows["min_signal"].on_change(255.0)
    assert view.annotation.counts()["total"] == 1
    assert len(view.layer_circles.data) == 1
    view.rows["min_signal"].on_change(0.0)
    assert len(view.layer_circles.data) == 6


def test_circle_filter_only_changes_what_is_drawn(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    view.annotation.set_label([0], "ambiguous")
    view._edited()
    counts = view.annotation.counts()
    drawn = {}
    for value in ("all", "green", "red", "ambiguous", "none"):
        view.circle_filter.setCurrentIndex(view.circle_filter.findData(value))
        wait()
        drawn[value] = len(view.layer_circles.data)
        assert view.annotation.counts() == counts
    assert drawn == {"all": 5, "green": counts["green"], "red": counts["red"], "ambiguous": 1, "none": 0}
    view.circle_filter.setCurrentIndex(view.circle_filter.findData("red"))
    assert "only red" in view.counts_label.text()

    view.save()  # saving includes the circles that are not drawn
    assert json.loads(saved_file(window).read_text())["counts"]["total"] == 5
    assert len(json.loads(saved_file(window).read_text())["circles"]) == 5


def test_circles_not_drawn_cannot_be_deleted_by_accident(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    view.circle_filter.setCurrentIndex(view.circle_filter.findData("red"))
    wait()
    click(view, 150, 150, Qt.RightButton)  # a green colony, not drawn
    assert len(view.annotation.circles) == 5
    click(view, 300, 150, Qt.RightButton)  # a red colony
    assert len(view.annotation.circles) == 4 and len(view.layer_circles.data) == 1


def test_circle_filter_says_when_a_new_circle_is_not_shown_and_detect_shows_all(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    view.circle_filter.setCurrentIndex(view.circle_filter.findData("red"))
    wait()
    key(view, Qt.Key_G)
    click(view, 100, 400)
    assert view.annotation.circles["label"].iloc[-1] == "green"
    assert "does not show it" in view.message.text()
    view.detect()
    assert view.circle_filter.currentData() == "all" and len(view.layer_circles.data) == len(view.annotation.circles)


def test_selection_follows_the_right_circles_under_a_filter(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    view.circle_filter.setCurrentIndex(view.circle_filter.findData("red"))
    wait()
    key(view, Qt.Key_S)
    drag(view, (280, 130), (320, 170))
    assert len(view.layer_circles.selected_data) == 1
    row = view._selected_rows()[0]
    assert view.annotation.circles.loc[row, "x"] == pytest.approx(300, abs=3)
    key(view, Qt.Key_Delete)
    assert view.annotation.counts()["red"] == 1 and view.annotation.counts()["green"] == 3


def test_peaks_method_can_be_chosen_saved_and_reset(window):
    view = open_plate(window)
    view.method_box.setCurrentIndex(2)
    view._on_method(2)
    assert view.method_pages.currentIndex() == 2
    view.rows["peaks.colony_size"].on_change(1.5)
    view.detect()
    assert view.annotation.settings.method == "peaks" and len(view.annotation.circles) >= 1
    assert view.annotation.to_dict()["settings"]["peaks"]["colony_size"] == 1.5
    view._show_settings()
    assert view.method_box.currentData() == "peaks" and view.rows["peaks.colony_size"].value() == 1.5
    view._detect_defaults()
    assert view.annotation.settings.method == "log" and view.annotation.settings.peaks.colony_size == 1.0


def test_method_choice_and_section_defaults(window):
    view = open_plate(window)
    view.method_box.setCurrentIndex(1)
    view._on_method(1)
    view.rows["foreground.split"].on_change(0.2)
    view.detect()
    assert view.annotation.settings.method == "foreground" and len(view.annotation.circles) >= 5
    view._detect_defaults()
    assert view.annotation.settings.method == "log" and view.annotation.settings.foreground.split == 0.4
    assert view.method_pages.currentIndex() == 0


def test_copy_previous_plate_settings_keeps_this_plates_wall(window):
    view = open_plate(window)
    view.rows["log.threshold"].on_change(25.0)
    wall = view.annotation.settings.wall = (240.0, 240.0, 230.0)
    key(view, Qt.Key_N)
    assert view.annotation.settings.log.threshold == 11.0  # a new plate starts from the defaults
    other = view.annotation.settings.wall
    view._use_previous()
    assert view.annotation.settings.log.threshold == 25.0 and view.rows["log.threshold"].value() == 25.0
    assert view.annotation.settings.wall == other != wall


def test_revert_and_start_from_scratch(window):
    view = open_plate(window)
    view.detect()
    view.classify()
    view.save()
    click(view, 100, 400)
    view.revert_to_saved()
    assert len(view.annotation.circles) == 5
    assert window.project.status("s_d1").state == SAVED

    saved = saved_file(window).read_text()
    view.start_from_scratch()
    assert len(view.annotation.circles) == 0 and saved_file(window).read_text() == saved
    assert window.project.status("s_d1").state == UNSAVED

    key(view, Qt.Key_N)
    view.detect()
    view.start_from_scratch()  # never saved: back to not started
    assert window.project.status("s_d2").state == NOT_STARTED


def test_flag_and_saving_a_flagged_plate(window):
    view = open_plate(window)
    view.flag_button.click()
    wait()
    assert "Flagged" in view.flag_button.text()
    view.flush()
    assert window.project.status("s_d1").flagged
    assert "⚑" in window.grid.tiles["s_d1"].title.text()
    view.save()
    assert json.loads(saved_file(window).read_text())["flagged"] is True
    assert ",True," in (window.project.results_dir / "counts.csv").read_text()


def test_views_show_the_right_layers(window):
    view = open_plate(window)
    view.view_box.setCurrentText("Detection image")
    wait()
    assert view.layer_detection.visible and not view.layer_green.visible
    view.view_box.setCurrentText("No background")
    wait()
    assert view.layer_green.visible and not view.layer_detection.visible
    assert view.layer_green.data.max() < view.images.plate.green.max()
    key(view, Qt.Key_V)
    assert not view.layer_circles.visible


def test_grid_click_opens_plate_and_back(window):
    tile = window.grid.tiles["s_d2"]
    assert tile.picture.pixmap() is not None and not tile.picture.pixmap().isNull()
    QTest.mouseClick(tile, Qt.LeftButton)
    wait(150)
    assert window.stack.currentWidget() is window.plate and window.plate.name == "s_d2"
    window.plate._go_back()
    assert window.stack.currentWidget() is window.grid


def test_manual_shift_moves_channels_and_wall_can_be_refit(window):
    view = open_plate(window)
    before = view.images.plate.red.copy()
    view.rows["shift_x"].on_change(view.annotation.settings.shift[0] + 20)
    assert not np.array_equal(before, view.images.plate.red)
    wall = view.annotation.settings.wall
    view.rows["wall_radius"].on_change(100.0)
    assert view.annotation.settings.wall[2] == 100.0
    view._fit_wall()
    assert view.annotation.settings.wall[2] == pytest.approx(wall[2], abs=5)


def test_start_page_checks_the_folders(main_window, tmp_path, monkeypatch):
    monkeypatch.setattr("semafor.app.QSettings", lambda *_: SimpleNamespace(setValue=lambda *_: None))
    opened = []
    page = main_window.start_page
    monkeypatch.setattr(page, "on_open", lambda *folders: opened.append(folders))
    page.images.setText(str(tmp_path / "missing"))
    page.results.setText(str(tmp_path / "results"))
    page.submit()
    assert "existing images folder" in page.problem.text() and not opened
    page.images.setText(str(tmp_path))
    page.submit()
    assert "No cy2/cy3 image pairs" in page.problem.text() and not opened
    (tmp_path / "s").mkdir()
    for channel in (2, 3):
        cv2.imencode(".tif", np.zeros((50, 50), np.uint8))[1].tofile(tmp_path / "s" / f"d1_cy{channel}.tif")
    page.results.setText("")
    page.submit()
    assert "results folder" in page.problem.text() and not opened
    page.results.setText(str(tmp_path / "results"))
    page.submit()
    assert opened == [(tmp_path, tmp_path / "results")]
    assert not (tmp_path / "results").exists()  # nothing is written until there is something to write
