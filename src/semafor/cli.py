"""Command-line entry point: ``uv run semafor`` opens the app."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="semafor", description="Count green and red colonies on agar plates.")
    parser.add_argument("--images", type=Path, help="images folder (by default, chosen in the app)")
    parser.add_argument("--results", type=Path, help="results folder (by default, chosen in the app)")
    args = parser.parse_args()
    if (args.images is None) != (args.results is None):
        parser.error("give both --images and --results, or neither")

    from semafor.app import run  # imported here because napari is slow to load

    run(args.images, args.results)
