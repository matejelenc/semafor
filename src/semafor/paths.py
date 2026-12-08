"""Folders used by the project. All paths are relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"  # ChemiDoc TIFFs, one sub-folder per imaging session
PLATE_DIR = ROOT / "data" / "plates"  # aligned two-channel PNGs, one per plate
REGION_DIR = ROOT / "data" / "reference_regions"  # colonies clicked by a person, from scratch
RESULTS_DIR = ROOT / "results"
COLONY_DIR = RESULTS_DIR / "colonies"  # one CSV of counted colonies per plate
COUNTS_CSV = RESULTS_DIR / "counts.csv"  # one row per plate
