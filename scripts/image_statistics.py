"""Summary statistics of all plates and of the colonies the algorithm found on them.

Needs ``uv run semafor convert`` and ``uv run semafor detect`` to have been run.
Writes ``results/image_statistics.csv`` (one row per plate) and
``results/image_statistics.png``, which shows whether the default detector settings fit
the data: the colour ratio of every colony per imaging session (is a single red/green
threshold valid for all sessions?) and the distribution of colony radii (is the searched
radius range wide enough?).

Run with ``uv run python scripts/image_statistics.py``.
"""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from semafor import Params, load_plate, read_colonies
from semafor.detection import plate_mask
from semafor.paths import PLATE_DIR, PREDICTION_DIR, RESULTS_DIR

COLORS = {"green": "#1baf7a", "red": "#eb6834"}  # colour-blind-safe stand-ins for green / red
INK, MUTED = "#0b0b0b", "#52514e"


def plate_statistics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns per-plate statistics and all predicted colonies (with plate and session)."""
    rows, colonies = [], []
    for path in sorted(PLATE_DIR.glob("*.png")):
        plate = load_plate(path)
        inside = plate_mask(plate)
        found = read_colonies(PREDICTION_DIR / f"{plate.name}.csv")
        session = plate.name.split("_")[0]
        colonies.append(found.assign(plate=plate.name, session=session))
        rows.append(
            {
                "plate": plate.name,
                "session": session,
                "size_px": plate.green.shape[0],
                "cy2_background": np.median(plate.green[inside]),
                "cy3_background": np.median(plate.red[inside]),
                "cy2_saturated_pct": 100 * np.mean(plate.green[inside] >= 254),
                "cy3_saturated_pct": 100 * np.mean(plate.red[inside] >= 254),
                "colonies": len(found),
                "green": (found["label"] == "green").sum(),
                "red": (found["label"] == "red").sum(),
                "median_radius_px": found["radius"].median(),
                # colonies whose colour is close to the decision threshold
                "ambiguous_pct": 100 * np.mean(np.abs(found["log_ratio"] - Params().red_threshold) < 0.2),
            }
        )
    return pd.DataFrame(rows).round(2), pd.concat(colonies, ignore_index=True)


def plot(colonies: pd.DataFrame) -> Figure:
    """Colour ratio per session (left) and colony radius distribution (right)."""
    params = Params()
    fig = Figure(figsize=(13, 4.8))
    ratio_ax, radius_ax = fig.subplots(1, 2, width_ratios=[2, 1])
    sessions = sorted(colonies["session"].unique())
    rng = np.random.default_rng(0)
    for label, color in COLORS.items():
        part = colonies[colonies["label"] == label]
        x = part["session"].map(sessions.index) + rng.uniform(-0.35, 0.35, len(part))
        ratio_ax.scatter(x, part["log_ratio"], s=2, color=color, alpha=0.25, linewidths=0, label=f"labelled {label}")
    ratio_ax.axhline(params.red_threshold, color=INK, lw=1, ls="--")
    ratio_ax.text(len(sessions) - 0.5, params.red_threshold, " threshold", va="bottom", ha="right", color=MUTED)
    ratio_ax.set_xticks(range(len(sessions)), sessions, rotation=30, ha="right")
    ratio_ax.set_ylabel("log10(cy3 / cy2 brightness)")
    ratio_ax.set_title("Colony colour per imaging session", loc="left")
    for handle in ratio_ax.legend(markerscale=5, frameon=False, loc="upper left").legend_handles:
        handle.set_alpha(1)

    bins = np.arange(0, colonies["radius"].max() + 1, 0.5)
    radius_ax.hist(colonies["radius"], bins=bins, color="#2a78d6", rwidth=0.85)
    for value in (params.min_radius, params.max_radius):
        radius_ax.axvline(value, color=INK, lw=1, ls="--")
    radius_ax.set_xlabel("colony radius (px); dashed = searched range")
    radius_ax.set_ylabel("colonies")
    radius_ax.set_title("Colony size", loc="left")

    for ax in (ratio_ax, radius_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e4e0", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main() -> None:
    table, colonies = plate_statistics()
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "image_statistics.csv", index=False)
    plot(colonies).savefig(RESULTS_DIR / "image_statistics.png", dpi=150)
    print(table.to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}/image_statistics.csv and .png")


if __name__ == "__main__":
    main()
