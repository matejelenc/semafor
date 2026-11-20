"""Tests of detection, classification and the rules for editing a plate (SPEC.md section 4)."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from semafor.annotation import Annotation
from semafor.detection import (
    PlateImages,
    Settings,
    find_channel_peaks,
    find_foreground,
    find_log,
    label_from_ratio,
    measure,
    snap_circle,
    wall_mask,
)
from semafor.plates import Plate, find_pairs, shift_image
from semafor.project import NOT_STARTED, SAVED, UNSAVED, Project

SIZE = 500
WALL = (250.0, 250.0, 240.0)
GREEN_COLONIES = [(150, 150, 6), (200, 300, 6)]
RED_COLONIES = [(300, 150, 6), (350, 320, 6)]


def make_images(extra_red: list | None = None) -> PlateImages:
    """Makes a plate with two green and two red colonies on a dark background."""
    green, red = np.full((SIZE, SIZE), 20, np.float32), np.full((SIZE, SIZE), 20, np.float32)
    for x, y, r in GREEN_COLONIES:
        cv2.circle(green, (x, y), r, 180, -1)
    for x, y, r in [*RED_COLONIES, *(extra_red or [])]:
        cv2.circle(red, (x, y), r, 180, -1)
    return PlateImages(Plate("test", cv2.GaussianBlur(green, (0, 0), 1.5), cv2.GaussianBlur(red, (0, 0), 1.5)))


def new_annotation() -> Annotation:
    annotation = Annotation("test", "session", Settings(wall=WALL, shift=(0.0, 0.0)))
    annotation.settings.log.threshold = 5
    return annotation


@pytest.mark.parametrize("method", ["log", "foreground", "peaks"])
def test_all_methods_find_all_colonies(method):
    annotation, images = new_annotation(), make_images()
    annotation.settings.method = method
    annotation.settings.peaks.colony_size = 3.0  # suits these colonies of radius 6
    annotation.detect(images)
    assert len(annotation.circles) == 4
    assert annotation.circles["label"].isna().all()
    found = annotation.circles[["x", "y"]].to_numpy()
    for x, y, _ in GREEN_COLONIES + RED_COLONIES:
        assert np.hypot(*(found - [x, y]).T).min() < 2


def test_foreground_has_no_radius_limit_and_one_circle_per_big_colony():
    image = np.zeros((SIZE, SIZE), np.float32)
    cv2.circle(image, (250, 250), 30, 200, -1)
    found = find_foreground(image, wall_mask(image.shape, WALL), Settings().foreground)
    assert len(found) == 1 and found["radius"].iloc[0] == pytest.approx(30, abs=2)


def test_foreground_splits_two_touching_colonies():
    image = np.zeros((SIZE, SIZE), np.float32)
    cv2.circle(image, (240, 250), 10, 200, -1)
    cv2.circle(image, (258, 250), 10, 200, -1)
    found = find_foreground(image, wall_mask(image.shape, WALL), Settings().foreground)
    assert len(found) == 2


def _disc_channel(*discs: tuple[int, int, int, int]) -> np.ndarray:
    """Draws discs (x, y, radius, brightness), blurs them as the camera does and removes nothing else."""
    image = np.zeros((SIZE, SIZE), np.float32)
    for x, y, radius, brightness in discs:
        cv2.circle(image, (x, y), radius, brightness, -1)
    return cv2.GaussianBlur(image, (0, 0), 1.5)


def test_peaks_split_touching_colonies_that_log_merges():
    image = _disc_channel((245, 250, 5, 150), (255, 250, 5, 150))
    mask, settings = wall_mask(image.shape, WALL), Settings()
    settings.peaks.colony_size = 2.0
    assert len(find_log(image, mask, settings.log)) == 1
    assert len(find_channel_peaks(image, np.zeros_like(image), mask, settings.peaks)) == 2


def test_peaks_find_a_faint_colony_next_to_a_bright_one_of_the_other_colour():
    green, red = _disc_channel((245, 250, 5, 200)), _disc_channel((257, 250, 5, 60))
    settings = Settings()
    settings.peaks.colony_size = 2.0
    assert len(find_channel_peaks(green, red, wall_mask(green.shape, WALL), settings.peaks)) == 2


def test_peaks_ignore_bleed_through_and_count_a_colony_once():
    green, settings = _disc_channel((250, 250, 5, 200)), Settings().peaks
    settings.colony_size = 2.0
    settings.threshold = 1.0  # so that the 10 % leak is itself strong enough to be a peak
    found = find_channel_peaks(green, 0.1 * green, wall_mask(green.shape, WALL), settings)
    assert len(found) == 1  # no second colony from the 10 % leaking into cy3
    yellow = find_channel_peaks(green, green.copy(), wall_mask(green.shape, WALL), settings)
    assert len(yellow) == 1  # as bright in both channels: one colony, not two


def test_peaks_respect_the_mask_and_an_empty_image():
    image = _disc_channel((250, 8, 5, 200))
    settings = Settings().peaks
    assert len(find_channel_peaks(image, 0 * image, wall_mask(image.shape, WALL), settings)) == 0
    assert len(find_channel_peaks(0 * image, 0 * image, wall_mask(image.shape, WALL), settings)) == 0


def test_a_bigger_colony_size_gives_one_circle_on_a_big_colony():
    rng = np.random.default_rng(0)
    image = _disc_channel((250, 250, 20, 150)) + rng.normal(0, 4, (SIZE, SIZE)).astype(np.float32)
    image = np.clip(cv2.GaussianBlur(image, (0, 0), 1), 0, None)
    mask, settings = wall_mask(image.shape, WALL), Settings().peaks
    assert len(find_channel_peaks(image, np.zeros_like(image), mask, settings)) > 1  # the default is too fine
    settings.colony_size = 6.0
    assert len(find_channel_peaks(image, np.zeros_like(image), mask, settings)) == 1


def test_circles_outside_the_wall_margin_are_dropped():
    image = np.zeros((SIZE, SIZE), np.float32)
    cv2.circle(image, (250, 8), 5, 200, -1)
    settings = Settings()
    settings.log.threshold = 5
    assert len(find_log(image, wall_mask(image.shape, WALL), settings.log)) == 0
    assert len(find_log(image, np.ones(image.shape, bool), settings.log)) == 1


def test_label_from_ratio_has_an_ambiguous_band():
    labels = label_from_ratio(np.array([-1.0, -0.2, 0.5]), -0.45, 0.0)
    assert labels.tolist() == ["green", "ambiguous", "red"]


def test_classify_uses_colour_and_thresholds_update_live():
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    annotation.classify(images)
    assert annotation.counts() == {"green": 2, "red": 2, "ambiguous": 0, "unclassified": 0, "total": 4}
    annotation.settings.t_green, annotation.settings.t_red = -5.0, 5.0
    annotation.apply_thresholds()
    assert annotation.counts()["ambiguous"] == 4


def test_measure_sees_a_two_colour_overlap_as_a_mixed_ratio():
    images = make_images(extra_red=[(150, 150, 6)])
    annotation = new_annotation()
    annotation.detect(images)
    annotation.classify(images)
    circles = annotation.circles
    overlap = circles[(circles["x"] - 150).abs().lt(3) & (circles["y"] - 150).abs().lt(3)]
    assert overlap["label"].iloc[0] == "ambiguous"


def test_detect_keeps_manual_circles_and_does_not_restore_deleted_ones():
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    first = annotation.circles.index[0]
    position = annotation.circles.loc[first, ["x", "y"]].to_numpy()
    annotation.delete([first])
    annotation.add(50.0, 50.0, 5.0, images)
    annotation.detect(images)
    assert len(annotation.circles) == 4  # 3 found again + 1 manual
    assert (annotation.circles["source"] == "manual").sum() == 1
    assert np.hypot(*(annotation.circles[["x", "y"]].to_numpy() - position).T).min() > 3


def test_detect_does_not_put_a_circle_on_top_of_a_manual_one():
    annotation, images = new_annotation(), make_images()
    annotation.add(150.0, 150.0, 6.0, images)
    annotation.detect(images)
    assert len(annotation.circles) == 4


def test_classify_keeps_colours_set_by_hand():
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    annotation.classify(images)
    green = annotation.circles.index[annotation.circles["label"] == "green"][0]
    annotation.set_label([green], "red")
    annotation.classify(images)
    assert annotation.circles.loc[green, "label"] == "red"
    assert annotation.counts()["red"] == 3


def test_circle_added_after_classify_gets_a_colour_immediately():
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    annotation.add(150.0, 150.0, 6.0, images)
    assert annotation.counts()["unclassified"] == 5
    annotation.classify(images)
    annotation.add(350.0, 320.0, 6.0, images)
    assert annotation.circles["label"].iloc[-1] == "red"


def test_min_signal_hides_only_the_algorithms_circles():
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    annotation.add(50.0, 50.0, 5.0, images)  # nothing bright there
    annotation.classify(images)
    annotation.settings.min_signal = 100.0
    assert annotation.counts()["total"] == 5
    faint = annotation.circles[annotation.circles["source"] == "manual"]
    assert faint["signal"].iloc[0] < 100
    annotation.settings.min_signal = 255.0
    assert annotation.counts()["total"] == 1  # only the manual one


def test_moving_or_resizing_makes_a_circle_manual_and_updates_its_colour():
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    annotation.classify(images)
    circles = annotation.circles
    green = circles.index[circles["label"] == "green"][0]
    annotation.move([green], np.array([[300.0, 150.0]]), images)  # onto a red colony
    assert annotation.circles.loc[green, "source"] == "manual"
    assert annotation.circles.loc[green, "label"] == "red"
    radius = annotation.circles.loc[green, "radius"]
    annotation.resize([green], 2.0, images)
    assert annotation.circles.loc[green, "radius"] == pytest.approx(2 * radius)


def test_undo_and_redo():
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    annotation.delete([0])
    assert len(annotation.circles) == 3 and len(annotation.deleted) == 1
    assert annotation.undo()
    assert len(annotation.circles) == 4 and len(annotation.deleted) == 0
    assert annotation.redo()
    assert len(annotation.circles) == 3
    assert annotation.undo() and annotation.undo() and not annotation.undo()
    assert len(annotation.circles) == 0


def test_save_is_refused_while_a_circle_has_no_colour(tmp_path):
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    assert not annotation.can_save()
    annotation.classify(images)
    assert annotation.can_save()


def test_json_round_trip_keeps_everything():
    annotation, images = new_annotation(), make_images()
    annotation.detect(images)
    annotation.delete([0])
    annotation.add(50.0, 50.0, 5.0, images, label="ambiguous")
    annotation.classify(images)
    annotation.settings.min_signal = 100.0
    annotation.flagged = True
    values = json.loads(json.dumps(annotation.to_dict()))
    assert values["counts"]["ambiguous"] == 1
    assert len(values["hidden"]) == 0 or all(circle["source"] == "auto" for circle in values["hidden"])
    again = Annotation.from_dict(values)
    assert again.flagged and again.classified and again.settings.min_signal == 100.0
    assert len(again.circles) == len(annotation.circles) and len(again.deleted) == 1
    assert json.loads(json.dumps(again.to_dict())) == values
    again.classify(images)  # still works after loading
    assert again.circles.loc[again.circles["source"] == "manual", "label"].iloc[0] == "ambiguous"


def test_empty_annotation_round_trip():
    annotation = new_annotation()
    assert annotation.counts()["total"] == 0 and annotation.can_save()
    assert Annotation.from_dict(json.loads(json.dumps(annotation.to_dict()))).counts()["total"] == 0


def test_snap_finds_centre_and_radius_also_next_to_a_neighbour():
    image = np.zeros((SIZE, SIZE), np.float32)
    cv2.circle(image, (200, 200), 7, 200, -1)
    cv2.circle(image, (214, 200), 7, 200, -1)
    x, y, radius = snap_circle(cv2.GaussianBlur(image, (0, 0), 1), 201.0, 202.0, 3.0)
    assert (x, y) == pytest.approx((200, 200), abs=4)
    assert radius == pytest.approx(7, abs=2.5)


def test_snap_keeps_the_click_when_there_is_no_colony():
    assert snap_circle(np.zeros((SIZE, SIZE), np.float32), 100.0, 120.0, 4.0) == (100.0, 120.0, 4.0)


def test_shift_image_moves_by_minus_shift():
    image = np.zeros((50, 50), np.float32)
    image[20, 30] = 1
    moved = shift_image(image, (5.0, -3.0), (50, 50))
    assert np.unravel_index(moved.argmax(), moved.shape) == (23, 25)


def write_pair(folder: Path, prefix: str, tail: str = "_cy{}.tif") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    green, red = np.full((200, 200), 15, np.uint8), np.full((200, 200), 15, np.uint8)
    cv2.circle(green, (80, 80), 10, 200, -1)
    cv2.circle(red, (120, 110), 10, 200, -1)
    cv2.imencode(".tif", green)[1].tofile(folder / f"{prefix}{tail.format(2)}")
    cv2.imencode(".tif", red)[1].tofile(folder / f"{prefix}{tail.format(3)}")


def test_find_pairs_names_plates_and_reports_files_without_a_partner(tmp_path):
    write_pair(tmp_path / "20251204", "d1")
    write_pair(tmp_path / "20251204", "d2", "cy{}.TIFF")
    (tmp_path / "20251204" / "d3_cy2.tif").write_bytes(b"")
    (tmp_path / "20251204" / "notes.txt").write_text("not an image")
    pairs, unpaired = find_pairs(tmp_path)
    assert sorted(pairs) == ["20251204_d1", "20251204_d2"] and unpaired == ["20251204_d3"]


def test_project_states_and_counts_file(tmp_path):
    images_dir, results = tmp_path / "šumnik images", tmp_path / "results"
    write_pair(images_dir / "20251204", "d1")
    project = Project(images_dir, results)
    name = "20251204_d1"
    assert project.names == [name] and project.session(name) == "20251204"
    assert project.status(name).state == NOT_STARTED
    assert project.thumbnail(name).exists()

    images, shift = project.load_images(name)
    annotation = project.load_annotation(name)
    annotation.settings.shift, annotation.settings.wall = shift, (100.0, 100.0, 95.0)
    annotation.settings.log.threshold = 5
    annotation.detect(images)
    project.write_cache(annotation)
    assert project.status(name).state == UNSAVED
    assert not project.has_saved(name)
    with pytest.raises(ValueError):
        project.save(annotation)

    annotation.classify(images)
    project.save(annotation)
    status = project.status(name)
    assert status.state == SAVED and status.counts["total"] == len(annotation.circles)
    saved_copy = json.loads((results / "annotations" / f"{name}.json").read_text())

    annotation.delete([0])  # working on: the official annotation must not change
    project.write_cache(annotation)
    assert project.status(name).state == UNSAVED
    assert json.loads((results / "annotations" / f"{name}.json").read_text()) == saved_copy
    assert len(project.load_annotation(name).circles) == len(annotation.circles)
    assert len(project.load_saved(name).circles) == len(annotation.circles) + 1

    project.remove_cache(name)
    assert project.status(name).state == SAVED
    table = project.write_counts()
    assert table[["plate", "session"]].iloc[0].tolist() == [name, "20251204"]
    assert list(table.columns)[:6] == ["plate", "session", "green", "red", "ambiguous", "total"]
    assert (results / "counts.csv").exists()


def test_manual_shift_changes_the_red_channel(tmp_path):
    write_pair(tmp_path / "images" / "s", "d1")
    project = Project(tmp_path / "images", tmp_path / "results")
    aligned, found = project.load_images("s_d1")
    moved, used = project.load_images("s_d1", (found[0] + 10, found[1]))
    assert used == (found[0] + 10, found[1])
    assert not np.allclose(aligned.plate.red, moved.plate.red)
    again, _ = project.load_images("s_d1", found)
    assert np.array_equal(again.plate.red, aligned.plate.red)
