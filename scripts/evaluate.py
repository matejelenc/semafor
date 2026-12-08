"""Scores the algorithm against the regions a person clicked from scratch.

Positions are the truth, not the colour labels, and not the radius: the dots carry no size, so
several matching tolerances are reported. Counts matter more than tolerances here, because a
count is what gets reported, so ``count_error`` comes first.

``--holdout`` scores the sealed set, which nothing was ever tuned against. Keep it that way:
if you tune anything after looking at these numbers, they stop being a test.

Usage: uv run python scripts/evaluate.py [--holdout] [--floors 0 60 100]
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from semafor import count_colonies, load_plate
from semafor.paths import PLATE_DIR, REGION_DIR

TOLERANCES = (3.0, 5.0, 7.0, 10.0)


def agreement(found: pd.DataFrame, dots: pd.DataFrame, tolerance: float) -> float:
    """2 x matched / (found + clicked), pairing each dot with at most one colony."""
    if len(found) == 0 or len(dots) == 0:
        return 0.0
    distance = cdist(found[["x", "y"]].to_numpy(dtype=float), dots[["x", "y"]].to_numpy(dtype=float))
    allowed = distance <= tolerance
    rows, cols = linear_sum_assignment(np.where(allowed, distance, 1e9))
    return 2 * int(allowed[rows, cols].sum()) / (len(found) + len(dots))


def regions(folder) -> list[tuple[str, int, int, int]]:
    """Every annotated region in a folder; a region at (0, 0) is a whole plate."""
    out = []
    for csv in sorted(folder.glob("*.csv")):
        plate, _, rest = csv.stem.rpartition("_x")
        x0, _, y0 = rest.partition("_y")
        out.append((plate, int(x0), int(y0), 1113 if (int(x0), int(y0)) == (0, 0) else 100))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="score the sealed set")
    parser.add_argument("--floors", type=float, nargs="*", default=[60, 100],
                        help="extra faintness floors to try; the plate's own default is always "
                             "scored as well. Note 0 means no floor at all, which is not the "
                             "default: the default is half the plate's own faintest-colony rule")
    arguments = parser.parse_args()
    folder = REGION_DIR / "holdout" if arguments.holdout else REGION_DIR
    rows = []
    for name, x0, y0, size in regions(folder):
        plate = load_plate(PLATE_DIR / f"{name}.png")
        dots = pd.read_csv(folder / f"{name}_x{x0}_y{y0}.csv")
        for floor in [None, *arguments.floors]:
            found = count_colonies(plate, region=(x0, y0, size), green_min=floor, red_min=floor)
            square = found[(found.x >= x0) & (found.x < x0 + size)
                           & (found.y >= y0) & (found.y < y0 + size)]
            row = {"region": name, "floor": "default" if floor is None else f"{floor:g}", "clicked": len(dots), "found": len(square),
                   "count_error": (len(square) - len(dots)) / max(len(dots), 1)}
            row |= {f"agree_{t:g}px": agreement(square, dots, t) for t in TOLERANCES}
            rows.append(row)
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    best = table.groupby("region").agree_5px.max()
    print(f"\nbest per region at 5 px: mean {best.mean():.3f}, worst {best.min():.3f}")
    print("a person re-clicking the same regions agrees with themselves at about 0.88, "
          "so differences below ~0.08 are noise")


if __name__ == "__main__":
    main()
