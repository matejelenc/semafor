"""Comparing detected colonies with colonies checked by a person."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def match(predicted: pd.DataFrame, true: pd.DataFrame, min_distance: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Pairs predicted colonies with true colonies one-to-one.

    A predicted colony can only be paired with a true colony if its centre lies inside it,
    i.e. closer than the true radius (but at least ``min_distance`` px). Among the allowed
    pairings, the one with the smallest total distance is chosen (Hungarian algorithm).

    Returns:
        Row indices into ``predicted`` and into ``true`` of the matched pairs.
    """
    if len(predicted) == 0 or len(true) == 0:
        return np.array([], int), np.array([], int)
    distance = cdist(predicted[["x", "y"]].to_numpy(), true[["x", "y"]].to_numpy())
    allowed = distance <= np.maximum(true["radius"].to_numpy(), min_distance)
    rows, cols = linear_sum_assignment(np.where(allowed, distance, 1e9))
    keep = allowed[rows, cols]
    return rows[keep], cols[keep]


def evaluate(predicted: pd.DataFrame, true: pd.DataFrame) -> dict[str, float]:
    """Compares the colonies of one plate.

    Returns:
        Dictionary with:

        - ``true_green``, ``true_red``, ``pred_green``, ``pred_red``: colony counts;
        - ``precision``: fraction of predicted colonies that are real;
        - ``recall``: fraction of real colonies that were found;
        - ``label_accuracy``: fraction of found colonies with the correct colour;
        - ``score``: overall agreement, 2 × (found with correct colour) / (n_pred + n_true).
          It is 1 only if every colony is found, no extra ones are added and all colours
          are right.
    """
    rows, cols = match(predicted, true)
    correct = (predicted["label"].to_numpy()[rows] == true["label"].to_numpy()[cols]).sum()
    n_pred, n_true, n_matched = len(predicted), len(true), len(rows)
    return {
        "true_green": (true["label"] == "green").sum(),
        "true_red": (true["label"] == "red").sum(),
        "pred_green": (predicted["label"] == "green").sum(),
        "pred_red": (predicted["label"] == "red").sum(),
        "precision": n_matched / n_pred if n_pred else np.nan,
        "recall": n_matched / n_true if n_true else np.nan,
        "label_accuracy": correct / n_matched if n_matched else np.nan,
        "score": 2 * correct / (n_pred + n_true) if n_pred + n_true else np.nan,
    }
