"""The working state of one plate: its circles, edits and settings.

This module knows nothing about the user interface, so all rules of the app can be tested
without opening a window. The rules are in SPEC.md, section 4.

Each circle has a ``source`` (``auto``: found by the algorithm, ``manual``: added, moved or
resized by a person) and a ``label_source`` (``auto``: from the thresholds, ``manual``: set by
a person). Detect only replaces ``auto`` circles, and Classify only changes ``auto`` labels.
"""

from copy import deepcopy
from datetime import datetime

import numpy as np
import pandas as pd

from semafor.detection import (
    PlateImages,
    Settings,
    find_channel_peaks,
    find_foreground,
    find_log,
    label_from_ratio,
    measure,
    wall_mask,
)

COLUMNS = ["x", "y", "radius", "label", "log_ratio", "signal", "source", "label_source"]
LABELS = ["green", "red", "ambiguous"]
MAX_UNDO = 100


def _empty_circles() -> pd.DataFrame:
    return pd.DataFrame({
        "x": pd.Series(dtype=float), "y": pd.Series(dtype=float), "radius": pd.Series(dtype=float),
        "label": pd.Series(dtype=object), "log_ratio": pd.Series(dtype=float), "signal": pd.Series(dtype=float),
        "source": pd.Series(dtype=object), "label_source": pd.Series(dtype=object),
    })


def _empty_deleted() -> pd.DataFrame:
    return pd.DataFrame({"x": pd.Series(dtype=float), "y": pd.Series(dtype=float), "radius": pd.Series(dtype=float)})


def _near(found: pd.DataFrame, others: pd.DataFrame) -> np.ndarray:
    """Tells for each circle in ``found`` if its centre is within max(3, r / 2) of one in ``others``."""
    if len(found) == 0 or len(others) == 0:
        return np.zeros(len(found), bool)
    dx = found["x"].to_numpy()[:, None] - others["x"].to_numpy()
    dy = found["y"].to_numpy()[:, None] - others["y"].to_numpy()
    return (np.hypot(dx, dy) <= np.maximum(3.0, 0.5 * others["radius"].to_numpy())).any(axis=1)


class Annotation:
    """The circles, edits and settings of one plate.

    Attributes:
        plate: Plate name.
        session: Imaging session the plate belongs to.
        settings: Settings of the algorithm.
        circles: All circles, also those hidden by ``min_signal``; see the module docstring.
        deleted: Algorithm's circles that a person deleted. They do not come back in Detect.
        classified: True once Classify has run on the current circles.
        flagged: True if a person marked the plate as not reliably countable.
        coverage: Share of the dish that is bright; a hint for flagging.
        saved_at: Time of the last Save, or None.
    """

    def __init__(self, plate: str, session: str = "", settings: Settings | None = None) -> None:
        self.plate = plate
        self.session = session
        self.settings = settings or Settings()
        self.circles = _empty_circles()
        self.deleted = _empty_deleted()
        self.classified = False
        self.flagged = False
        self.coverage: float | None = None
        self.saved_at: str | None = None
        self._undo: list[tuple] = []
        self._redo: list[tuple] = []

    # Reading the state -----------------------------------------------------------------------

    def visible(self) -> np.ndarray:
        """Tells for each circle if it counts: only the algorithm's faint circles are hidden."""
        return ~((self.circles["source"] == "auto") & (self.circles["signal"] < self.settings.min_signal)).to_numpy()

    def counts(self) -> dict[str, int]:
        """Returns the number of green, red, ambiguous and unclassified circles, and the total."""
        labels = self.circles.loc[self.visible(), "label"]
        counts = {label: int((labels == label).sum()) for label in LABELS}
        counts["unclassified"] = int(labels.isna().sum())
        counts["total"] = len(labels)
        return counts

    def can_save(self) -> bool:
        """Saving is refused while any circle that counts has no colour."""
        return self.counts()["unclassified"] == 0

    # Algorithm steps -------------------------------------------------------------------------

    def detect(self, images: PlateImages) -> None:
        """Replaces the algorithm's circles; manual circles and deleted circles stay as they are."""
        self._remember()
        settings = self.settings
        green, red, detection_image = images.clean(settings.background_size)
        mask = wall_mask(detection_image.shape, settings.wall, settings.plate_margin)
        if settings.method == "log":
            found = find_log(detection_image, mask, settings.log)
        elif settings.method == "peaks":
            found = find_channel_peaks(green, red, mask, settings.peaks)
        else:
            found = find_foreground(detection_image, mask, settings.foreground)
        manual = self.circles[self.circles["source"] == "manual"].copy()
        found = found[~(_near(found, self.deleted) | _near(found, manual))]
        new = _empty_circles().reindex(range(len(found)))
        new[["x", "y", "radius"]] = found[["x", "y", "radius"]].to_numpy()
        new["source"], new["label_source"] = "auto", "auto"
        new["label"] = None
        manual.loc[manual["label_source"] == "auto", "label"] = None  # needs Classify again, like the new circles
        self.circles = pd.concat([manual, new], ignore_index=True) if len(manual) else new
        self.classified = False
        self._measure(images)

    def classify(self, images: PlateImages) -> None:
        """Measures every circle again and colours all circles not coloured by hand."""
        self._remember()
        self._measure(images)
        self.classified = True
        self.apply_thresholds()

    def apply_thresholds(self) -> None:
        """Updates the colours from the known ratios; does nothing before the first Classify."""
        if self.classified and len(self.circles):
            automatic = self.circles["label_source"] == "auto"
            labels = label_from_ratio(self.circles["log_ratio"].to_numpy(), self.settings.t_green, self.settings.t_red)
            self.circles.loc[automatic, "label"] = labels[automatic.to_numpy()]

    def _measure(self, images: PlateImages, rows: pd.Index | None = None) -> None:
        green, red, _ = images.clean(self.settings.background_size)
        rows = self.circles.index if rows is None else rows
        if len(rows):
            ratio, signal = measure(green, red, self.circles.loc[rows], self.settings.disc_fraction)
            self.circles.loc[rows, "log_ratio"], self.circles.loc[rows, "signal"] = ratio, signal

    # Edits -----------------------------------------------------------------------------------

    def add(self, x: float, y: float, radius: float, images: PlateImages, label: str | None = None) -> None:
        """Adds a manual circle. Without a ``label``, it is coloured if Classify has already run."""
        self._remember()
        row = len(self.circles)
        new = pd.DataFrame([{"x": x, "y": y, "radius": radius, "label": label, "log_ratio": np.nan, "signal": np.nan,
                             "source": "manual", "label_source": "manual" if label else "auto"}], index=[row])
        self.circles = pd.concat([self.circles, new]) if row else new
        self._measure(images, pd.Index([row]))
        if label is None and self.classified:
            self.apply_thresholds()

    def delete(self, rows: list[int]) -> None:
        """Deletes circles. Deleted circles of the algorithm are remembered for the next Detect."""
        if rows:
            self._remember()
            chosen = self.circles.loc[rows]
            removed = chosen.loc[chosen["source"] == "auto", ["x", "y", "radius"]]
            if len(removed):
                self.deleted = pd.concat([self.deleted, removed], ignore_index=True) if len(self.deleted) else removed.reset_index(drop=True)
            self.circles = self.circles.drop(index=rows).reset_index(drop=True)

    def move(self, rows: list[int], positions: np.ndarray, images: PlateImages) -> None:
        """Moves circles to new (x, y) positions, which makes them manual."""
        if rows:
            self._remember()
            self.circles.loc[rows, ["x", "y"]] = positions
            self._edited(rows, images)

    def resize(self, rows: list[int], factor: float, images: PlateImages) -> None:
        """Multiplies the radius of circles by ``factor``, which makes them manual."""
        if rows:
            self._remember()
            self.circles.loc[rows, "radius"] = (self.circles.loc[rows, "radius"] * factor).clip(lower=1.0)
            self._edited(rows, images)

    def _edited(self, rows: list[int], images: PlateImages) -> None:
        self.circles.loc[rows, "source"] = "manual"
        self._measure(images, pd.Index(rows))
        self.apply_thresholds()

    def set_label(self, rows: list[int], label: str) -> None:
        """Sets the colour of circles by hand; Classify will not change it."""
        if rows:
            self._remember()
            self.circles.loc[rows, "label"] = label
            self.circles.loc[rows, "label_source"] = "manual"

    # Undo ------------------------------------------------------------------------------------

    def _state(self) -> tuple:
        return self.circles.copy(), self.deleted.copy(), self.classified

    def _remember(self) -> None:
        self._undo = [*self._undo[-MAX_UNDO + 1:], self._state()]
        self._redo = []

    def undo(self) -> bool:
        """Goes one step back in circles and edits. Settings are not affected."""
        if not self._undo:
            return False
        self._redo.append(self._state())
        self.circles, self.deleted, self.classified = self._undo.pop()
        return True

    def redo(self) -> bool:
        """Repeats the step that was last undone."""
        if not self._redo:
            return False
        self._undo.append(self._state())
        self.circles, self.deleted, self.classified = self._redo.pop()
        return True

    # File format -----------------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Returns the plate in the JSON format of SPEC.md section 8.

        ``circles`` are the circles that count, ``hidden`` the ones hidden by ``min_signal``.
        """
        visible = self.visible()
        return {
            "format": 1,
            "plate": self.plate,
            "session": self.session,
            "saved_at": self.saved_at,
            "flagged": self.flagged,
            "coverage": None if self.coverage is None else round(self.coverage, 3),
            "classified": self.classified,
            "settings": deepcopy(self.settings.to_dict()),
            "circles": _records(self.circles[visible]),
            "hidden": _records(self.circles[~visible]),
            "deleted": self.deleted.round(1).to_dict("records"),
            "counts": {key: value for key, value in self.counts().items() if key != "unclassified"},
        }

    @classmethod
    def from_dict(cls, values: dict) -> "Annotation":
        """Makes an annotation from :meth:`to_dict` output."""
        annotation = cls(values["plate"], values.get("session", ""), Settings.from_dict(values["settings"]))
        circles = [*values["circles"], *values.get("hidden", [])]
        if circles:
            annotation.circles = pd.DataFrame(circles, columns=COLUMNS).astype({"label": object, "label_source": object})
        if values.get("deleted"):
            annotation.deleted = pd.DataFrame(values["deleted"], columns=["x", "y", "radius"])
        annotation.flagged = values.get("flagged", False)
        annotation.coverage = values.get("coverage")
        annotation.classified = values.get("classified", False)
        annotation.saved_at = values.get("saved_at")
        return annotation

    def stamp(self) -> None:
        """Records the current time as the time of the last Save."""
        self.saved_at = datetime.now().isoformat(timespec="seconds")


def _records(circles: pd.DataFrame) -> list[dict]:
    rounded = circles.round({"x": 1, "y": 1, "radius": 1, "log_ratio": 3, "signal": 1})
    records = rounded.astype(object).where(rounded.notna(), None).to_dict("records")
    return records
