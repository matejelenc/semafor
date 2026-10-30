"""Reading, aligning and saving plate images and colony tables.

Each plate is imaged twice on the ChemiDoc:

- **cy2** filter: green-fluorescent colonies are bright,
- **cy3** filter: red/orange-fluorescent colonies are bright.

The two images are cropped by hand, so they are shifted by up to ~60 px relative to each
other (there is no rotation or scaling). :func:`convert_folder` aligns every pair and saves
it as a single RGB PNG with red = cy3 and green = cy2. All other code works on these PNGs.

Colonies are stored as CSV tables with one row per colony and the columns
``x, y, radius`` (pixels, origin at the top-left corner) and ``label`` (``"green"`` or
``"red"``).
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


def read_channel(path: Path) -> np.ndarray:
    """Reads one ChemiDoc TIFF as a float32 grayscale image.

    The ChemiDoc exports grayscale images as RGB(A) and paints saturated pixels pure red.
    Taking the maximum over the colour channels turns those marks back into saturated values.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read {path}")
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
    shift = np.float32([[1, 0, -dx], [0, 1, -dy]])
    height, width = green.shape
    return cv2.warpAffine(red, shift, (width, height), flags=cv2.INTER_LINEAR), (dx, dy)


def find_pairs(folder: Path) -> dict[str, tuple[Path, Path]]:
    """Finds all cy2/cy3 image pairs in ``folder`` and its sub-folders.

    Files must be named ``<prefix>cy2.tif`` and ``<prefix>cy3.tif`` (an underscore before
    ``cy`` is optional). The plate name is ``<parent folder>_<prefix>``.

    Returns:
        Mapping from plate name to the (cy2 path, cy3 path) pair. Unpaired files are skipped
        with a warning.
    """
    found: dict[str, dict[str, Path]] = {}
    for path in sorted(folder.rglob("*.tif*")):
        match = _PAIR_PATTERN.match(path.stem)
        if match:
            name = f"{path.parent.name}_{match['prefix']}"
            found.setdefault(name, {})[match["channel"]] = path
    pairs = {}
    for name, channels in found.items():
        if set(channels) == {"2", "3"}:
            pairs[name] = (channels["2"], channels["3"])
        else:
            print(f"Warning: {name} has no matching cy2/cy3 partner, skipped.")
    return pairs


def save_plate(plate: Plate, folder: Path) -> Path:
    """Saves a plate as ``<folder>/<name>.png`` (red = cy3, green = cy2, blue = 0)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{plate.name}.png"
    bgr = np.dstack([np.zeros_like(plate.green), plate.green, plate.red])
    cv2.imwrite(str(path), np.clip(np.round(bgr), 0, 255).astype(np.uint8))
    return path


def load_plate(path: Path) -> Plate:
    """Loads a plate saved by :func:`save_plate`."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Could not read {path}")
    bgr = bgr.astype(np.float32)
    return Plate(name=Path(path).stem, green=bgr[..., 1], red=bgr[..., 2])


def convert_folder(raw_dir: Path, plate_dir: Path) -> None:
    """Aligns every new cy2/cy3 pair in ``raw_dir`` and saves it to ``plate_dir``.

    Plates that already exist in ``plate_dir`` are skipped.
    """
    for name, (cy2, cy3) in find_pairs(raw_dir).items():
        if (plate_dir / f"{name}.png").exists():
            continue
        green = read_channel(cy2)
        red, (dx, dy) = align(green, read_channel(cy3))
        save_plate(Plate(name, green, red), plate_dir)
        print(f"{name}: cy3 shifted by ({dx:+.1f}, {dy:+.1f}) px")


def read_colonies(path: Path) -> pd.DataFrame:
    """Reads a colony table; returns an empty table if the file does not exist."""
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS).astype({"x": float, "y": float, "radius": float, "label": str})
    return pd.read_csv(path)


def write_colonies(colonies: pd.DataFrame, path: Path) -> None:
    """Writes a colony table as CSV (coordinates rounded to 0.1 px)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    colonies.round({"x": 1, "y": 1, "radius": 1, "log_ratio": 3}).to_csv(path, index=False)
