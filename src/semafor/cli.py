"""Command-line entry point: ``uv run semafor <command>``.

Commands, in the order of the usual workflow:

- ``convert``: align new cy2/cy3 image pairs from ``data/raw/`` into ``data/plates/``;
- ``detect``: find and classify colonies on new plates, into ``data/predictions/``;
- ``annotate``: open the app for checking and correcting colonies;
- ``count``: write the number of green and red colonies per plate to ``results/counts.csv``.
"""

import argparse

import pandas as pd

from semafor.detection import detect
from semafor.paths import ANNOTATION_DIR, PLATE_DIR, PREDICTION_DIR, RAW_DIR, RESULTS_DIR
from semafor.plates import convert_folder, load_plate, read_colonies, write_colonies


def detect_new_plates() -> None:
    """Runs the detector on every plate that has no prediction yet."""
    for path in sorted(PLATE_DIR.glob("*.png")):
        output = PREDICTION_DIR / f"{path.stem}.csv"
        if not output.exists():
            colonies = detect(load_plate(path))
            write_colonies(colonies, output)
            print(f"{path.stem}: {len(colonies)} colonies")


def count() -> pd.DataFrame:
    """Counts green and red colonies on every plate and saves the table.

    Checked annotations are used where they exist, otherwise the algorithm's predictions
    (marked ``checked = False``).
    """
    rows = []
    for path in sorted(PLATE_DIR.glob("*.png")):
        annotation = ANNOTATION_DIR / f"{path.stem}.csv"
        checked = annotation.exists()
        labels = read_colonies(annotation if checked else PREDICTION_DIR / f"{path.stem}.csv")["label"]
        n_green, n_red = (labels == "green").sum(), (labels == "red").sum()
        rows.append({"plate": path.stem, "green": n_green, "red": n_red, "total": n_green + n_red, "checked": checked})
    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "counts.csv", index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(prog="semafor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("convert", help="align new image pairs from data/raw/")
    commands.add_parser("detect", help="find colonies on new plates")
    annotate = commands.add_parser("annotate", help="open the annotation app")
    annotate.add_argument("plate", nargs="?", help="plate to start with, e.g. 20251204_d1")
    commands.add_parser("count", help="count colonies per plate into results/counts.csv")
    args = parser.parse_args()

    if args.command == "convert":
        convert_folder(RAW_DIR, PLATE_DIR)
    elif args.command == "detect":
        detect_new_plates()
    elif args.command == "annotate":
        from semafor.app import run  # imported here because napari is slow to load

        run(args.plate)
    elif args.command == "count":
        print(count().to_string(index=False))
        print(f"\nSaved to {RESULTS_DIR / 'counts.csv'}")
