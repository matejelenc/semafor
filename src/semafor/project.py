"""The two folders the app works with: images (read only) and results.

The layout of the results folder is described in SPEC.md, section 2.
"""

import json
import os
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from semafor.annotation import Annotation
from semafor.detection import PlateImages, Settings
from semafor.plates import Plate, align, find_pairs, load_plate, read_channel, save_plate, shift_image, write_png

NOT_STARTED, UNSAVED, SAVED = "not started", "unsaved", "saved"
THUMBNAIL_SIZE = 220


@dataclass
class PlateStatus:
    """What the grid shows for one plate."""

    state: str
    flagged: bool
    counts: dict | None


def _write_json(path: Path, values: dict) -> None:
    """Writes to a temporary name first, so that a crash cannot leave half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(values, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class Project:
    """Finds plates, prepares their images and stores their annotations.

    Attributes:
        images_dir: Folder with one sub-folder of TIFF pairs per imaging session.
        results_dir: Folder in which the app writes everything.
        pairs: Mapping from plate name to its (cy2 path, cy3 path).
        unpaired: Names of plates that have only one of their two images.
    """

    def __init__(self, images_dir: Path, results_dir: Path) -> None:
        self.images_dir, self.results_dir = Path(images_dir), Path(results_dir)
        self.pairs, self.unpaired = find_pairs(self.images_dir)
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)  # thumbnails are made in the background

    @property
    def names(self) -> list[str]:
        """Plate names in order."""
        return sorted(self.pairs)

    def session(self, name: str) -> str:
        """Returns the imaging session (the folder of the images) of a plate."""
        return self.pairs[name][0].parent.name

    def _path(self, folder: str, name: str, suffix: str = ".json") -> Path:
        return self.results_dir / folder / f"{name}{suffix}"

    # Images ----------------------------------------------------------------------------------

    def _aligned(self, name: str) -> tuple[Plate, tuple[float, float]]:
        """Returns the aligned plate and its shift, aligning it the first time it is needed."""
        png, shift_file = self._path("plates", name, ".png"), self._path("plates", name)
        with self._locks[name]:
            if not (png.exists() and shift_file.exists()):
                green = read_channel(self.pairs[name][0])
                red, shift = align(green, read_channel(self.pairs[name][1]))
                save_plate(Plate(name, green, red), png.parent)
                _write_json(shift_file, {"shift": [round(float(value), 2) for value in shift]})
            return load_plate(png), tuple(_read_json(shift_file)["shift"])

    def load_images(self, name: str, shift: tuple[float, float] | None = None) -> tuple[PlateImages, tuple[float, float]]:
        """Returns the images of a plate.

        Args:
            name: Plate name.
            shift: Shift between the channels. By default the automatically found one.

        Returns:
            The images and the shift that was used.
        """
        plate, found = self._aligned(name)
        if shift is None or tuple(shift) == found:
            return PlateImages(plate), found
        green = read_channel(self.pairs[name][0])
        red = shift_image(read_channel(self.pairs[name][1]), shift, green.shape)
        return PlateImages(Plate(name, green, red)), tuple(shift)

    def thumbnail(self, name: str) -> Path:
        """Returns the path of a plate's small image, making it if needed."""
        path = self._path("thumbnails", name, ".png")
        if not path.exists():
            plate, _ = self._aligned(name)
            top = max(float(np.percentile(np.maximum(plate.green, plate.red), 99.7)), 1.0)
            scaled = [np.clip(channel / top * 255, 0, 255) for channel in (plate.green, plate.red)]
            bgr = np.dstack([np.zeros_like(scaled[0]), *scaled]).astype(np.uint8)
            write_png(path, cv2.resize(bgr, (THUMBNAIL_SIZE, THUMBNAIL_SIZE), interpolation=cv2.INTER_AREA))
        return path

    # Annotations -----------------------------------------------------------------------------

    def new_annotation(self, name: str) -> Annotation:
        """Returns an empty annotation with default settings."""
        return Annotation(name, self.session(name), Settings())

    def load_annotation(self, name: str) -> Annotation:
        """Returns the working copy of a plate, else its saved annotation, else an empty one."""
        values = _read_json(self._path("cache", name)) or _read_json(self._path("annotations", name))
        return Annotation.from_dict(values) if values else self.new_annotation(name)

    def load_saved(self, name: str) -> Annotation | None:
        """Returns the saved annotation of a plate, if there is one."""
        values = _read_json(self._path("annotations", name))
        return Annotation.from_dict(values) if values else None

    def has_saved(self, name: str) -> bool:
        """Tells if a plate has a saved annotation."""
        return self._path("annotations", name).exists()

    def write_cache(self, annotation: Annotation) -> None:
        """Stores the working copy. This never touches the saved annotation."""
        _write_json(self._path("cache", annotation.plate), annotation.to_dict())

    def remove_cache(self, name: str) -> None:
        """Deletes the working copy of a plate."""
        self._path("cache", name).unlink(missing_ok=True)

    def save(self, annotation: Annotation) -> None:
        """Writes the official annotation and updates ``counts.csv``.

        Raises:
            ValueError: If some circles have no colour yet.
        """
        if not annotation.can_save():
            raise ValueError("Some circles have no colour yet.")
        annotation.stamp()
        values = annotation.to_dict()
        _write_json(self._path("annotations", annotation.plate), values)
        _write_json(self._path("cache", annotation.plate), values)
        self.write_counts()

    def status(self, name: str) -> PlateStatus:
        """Returns the state of a plate, from the files in the results folder."""
        cache, saved = _read_json(self._path("cache", name)), _read_json(self._path("annotations", name))
        if cache is None and saved is None:
            return PlateStatus(NOT_STARTED, False, None)
        current = cache if cache is not None else saved
        state = SAVED if saved is not None and (cache is None or cache == saved) else UNSAVED
        return PlateStatus(state, current.get("flagged", False), current.get("counts"))

    def write_counts(self) -> pd.DataFrame:
        """Rewrites ``counts.csv`` with one row per saved plate, and returns the table."""
        rows = []
        for path in sorted((self.results_dir / "annotations").glob("*.json")):
            values = _read_json(path)
            circles = values["circles"]
            rows.append({
                "plate": values["plate"],
                "session": values.get("session", ""),
                **values["counts"],
                "flagged": values["flagged"],
                "coverage": values["coverage"],
                "n_added": sum(circle["source"] == "manual" for circle in circles),
                "n_deleted": len(values["deleted"]),
                "n_relabelled": sum(circle["label_source"] == "manual" for circle in circles),
                "saved_at": values["saved_at"],
            })
        columns = ["plate", "session", "green", "red", "ambiguous", "total", "flagged", "coverage",
                   "n_added", "n_deleted", "n_relabelled", "saved_at"]
        table = pd.DataFrame(rows, columns=columns)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(self.results_dir / "counts.csv", index=False)
        return table
