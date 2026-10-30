"""Folders used by the project. All paths are relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"  # ChemiDoc TIFFs, one sub-folder per imaging session
PLATE_DIR = ROOT / "data" / "plates"  # aligned two-channel PNGs, one per plate
PREDICTION_DIR = ROOT / "data" / "predictions"  # colonies found by the algorithm
ANNOTATION_DIR = ROOT / "data" / "annotations"  # colonies checked by a person
RESULTS_DIR = ROOT / "results"
