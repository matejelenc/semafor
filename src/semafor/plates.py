"""Reading, aligning and saving plate images and colony tables.

Each plate is imaged twice on the ChemiDoc:

- **cy2** filter: green-fluorescent colonies are bright,
- **cy3** filter: red/orange-fluorescent colonies are bright.

The two images are cropped by hand, so they are shifted by up to ~60 px relative to each
other (there is no rotation or scaling). Every pair is aligned and saved as a single RGB PNG
with red = cy3 and green = cy2.

The scripts read colonies from CSV tables with one row per colony and the columns ``x, y,
radius`` (pixels, origin at the top-left corner) and ``label``. The app has its own format;
see :mod:`semafor.annotation`.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COLUMNS = ["x", "y", "radius", "label"]
_PAIR_PATTERN = re.compile(r"^(?P<prefix>.*?)_?cy(?P<channel>[23])$", re.IGNORECASE)


@dataclass
class Plate:
    """Aligned two-channel image of one agar plate.

    Attributes:
        name: Plate name: imaging session folder + file prefix, e.g. ``"20251204_d1"``.
        green: cy2 image as float32 array of shape (height, width), raw 0-255 intensities.
        red: cy3 image aligned to ``green``, same shape and intensity scale.
    """

    name: str
    green: np.ndarray
    red: np.ndarray


def _read_image(path: Path, flags: int) -> np.ndarray:
    """Reads an image; unlike ``cv2.imread``, this also works for non-English paths on Windows."""
    image = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    if image is None:
        raise OSError(f"Could not read {path}")
    return image


def read_channel(path: Path) -> np.ndarray:
    """Reads one ChemiDoc TIFF as a float32 grayscale image.

    The ChemiDoc exports grayscale images as RGB(A) and paints saturated pixels pure red.
    Taking the maximum over the colour channels turns those marks back into saturated values.
    """
    image = _read_image(path, cv2.IMREAD_UNCHANGED)
    if image.ndim == 3:
        image = image[..., :3].max(axis=2)
    return image.astype(np.float32)


def align(green: np.ndarray, red: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Shifts the red image so that it lies on top of the green one.

    The shift is found by phase correlation of the blurred log-images, in which the plate
    rim, the agar glow and the colonies all contribute.

    Args:
        green: cy2 image (the reference).
        red: cy3 image of the same plate, possibly of a different size.

    Returns:
        The red image resampled into the frame of the green image (pixels with no data are
        0) and the applied (dx, dy) shift in pixels.
    """
    size = max(*green.shape, *red.shape)

    def prepare(image: np.ndarray) -> np.ndarray:
        padded = np.zeros((size, size), np.float32)
        padded[: image.shape[0], : image.shape[1]] = np.log1p(image)
        return cv2.GaussianBlur(padded, (0, 0), 3)

    window = cv2.createHanningWindow((size, size), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(prepare(green), prepare(red), window)
    return shift_image(red, (dx, dy), green.shape), (dx, dy)


def shift_image(image: np.ndarray, shift: tuple[float, float], shape: tuple[int, int]) -> np.ndarray:
    """Moves an image by minus ``shift`` = (dx, dy) into a frame of the given (height, width)."""
    matrix = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
    return cv2.warpAffine(image, matrix, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)


def find_pairs(folder: Path) -> tuple[dict[str, tuple[Path, Path]], list[str]]:
    """Finds all cy2/cy3 image pairs in ``folder`` and its sub-folders.

    Files must be named ``<prefix>cy2.tif`` and ``<prefix>cy3.tif`` (an underscore before
    ``cy`` is optional, ``.tiff`` and upper case are fine). The plate name is
    ``<parent folder>_<prefix>``.

    Returns:
        Mapping from plate name to the (cy2 path, cy3 path) pair, and the names of plates
        that have only one of the two files.
    """
    found: dict[str, dict[str, Path]] = {}
    for path in sorted(folder.rglob("*")):
        match = _PAIR_PATTERN.match(path.stem)
        if match and path.suffix.lower() in (".tif", ".tiff"):
            name = f"{path.parent.name}_{match['prefix']}"
            found.setdefault(name, {})[match["channel"]] = path
    pairs = {name: (files["2"], files["3"]) for name, files in found.items() if set(files) == {"2", "3"}}
    return pairs, [name for name in found if name not in pairs]


def save_plate(plate: Plate, folder: Path) -> Path:
    """Saves a plate as ``<folder>/<name>.png`` (red = cy3, green = cy2, blue = 0)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{plate.name}.png"
    bgr = np.dstack([np.zeros_like(plate.green), plate.green, plate.red])
    write_png(path, np.clip(np.round(bgr), 0, 255).astype(np.uint8))
    return path


def write_png(path: Path, image: np.ndarray) -> None:
    """Writes an image as PNG; unlike ``cv2.imwrite``, this works for non-English paths on Windows."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", image)[1].tofile(path)


def load_plate(path: Path) -> Plate:
    """Loads a plate saved by :func:`save_plate`."""
    bgr = _read_image(path, cv2.IMREAD_COLOR).astype(np.float32)
    return Plate(name=Path(path).stem, green=bgr[..., 1], red=bgr[..., 2])


def read_colonies(path: Path) -> pd.DataFrame:
    """Reads a colony table; returns an empty table if the file does not exist."""
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS).astype({"x": float, "y": float, "radius": float, "label": str})
    return pd.read_csv(path)


def write_colonies(colonies: pd.DataFrame, path: Path) -> None:
    """Writes a colony table as CSV (coordinates rounded to 0.1 px)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    colonies.round({"x": 1, "y": 1, "radius": 1, "log_ratio": 3}).to_csv(path, index=False)
