"""Tunes the detector on the checked plates and estimates how well it works.

1. Every combination of the settings in ``GRID`` is run on every plate that has a checked
   annotation in ``data/annotations/``, and compared with it (``results/gridsearch.csv``).
2. The best settings are those with the highest ``score`` (see
   :func:`semafor.evaluation.evaluate`), pooled over all colonies. Copy them into ``Params``
   in ``src/semafor/detection.py``.
3. Performance on *new* plates is estimated honestly with leave-one-session-out
   cross-validation: for every imaging session, the settings are chosen on the other
   sessions only and then evaluated on the left-out one (``results/performance.csv``,
   ``results/performance.png``).

Run with ``uv run python scripts/gridsearch.py``. Takes a few minutes.
"""

import itertools

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from joblib import Parallel, delayed

from semafor import Params, detect, load_plate, read_colonies
from semafor.detection import plate_mask
from semafor.evaluation import evaluate
from semafor.paths import ANNOTATION_DIR, PLATE_DIR, RESULTS_DIR

GRID = {
    "min_radius": [2.0, 3.0, 4.0],
    "max_radius": [8.0, 10.0, 13.0],
    "threshold": [4.0, 6.0, 8.0, 11.0, 15.0],
}
PLATE_MARGINS = [0.0, 0.01, 0.02, 0.03, 0.05]  # cheap: only removes detections near the wall
RED_THRESHOLDS = [-0.6, -0.45, -0.3, -0.15, 0.0]  # cheap: only relabels, no new detection
SETTINGS = list(GRID) + ["plate_margin", "red_threshold"]
COLORS = {"green": "#1baf7a", "red": "#eb6834"}  # colour-blind-safe stand-ins for green / red
INK = "#0b0b0b"


def run_plate(name: str) -> list[dict]:
    """Evaluates all settings on one plate."""
    plate, true = load_plate(PLATE_DIR / f"{name}.png"), read_colonies(ANNOTATION_DIR / f"{name}.csv")
    masks = {margin: plate_mask(plate, margin) for margin in PLATE_MARGINS}
    rows = []
    for values in itertools.product(*GRID.values()):
        settings = dict(zip(GRID, values))
        detected = detect(plate, Params(**settings, plate_margin=min(PLATE_MARGINS)))
        for margin, mask in masks.items():
            predicted = detected[mask[detected["y"].astype(int), detected["x"].astype(int)]].reset_index(drop=True)
            for red_threshold in RED_THRESHOLDS:
                predicted["label"] = np.where(predicted["log_ratio"] > red_threshold, "red", "green")
                rows.append({"plate": name, **settings, "plate_margin": margin, "red_threshold": red_threshold,
                             **evaluate(predicted, true)})
    return rows


def best_settings(results: pd.DataFrame) -> pd.Series:
    """Settings with the highest score over all colonies of the plates in ``results``.

    The score is pooled over colonies (not averaged over plates), so that a plate with 20
    colonies does not weigh as much as a plate with 2000.
    """
    n = results[["true_green", "true_red", "pred_green", "pred_red"]].sum(axis=1)
    pooled = (results["score"] * n).groupby([results[s] for s in SETTINGS]).sum() / n.groupby(
        [results[s] for s in SETTINGS]).sum()
    return pd.Series(pooled.idxmax(), index=SETTINGS)


def summarise(performance: pd.DataFrame) -> str:
    """Text summary of the per-plate performance, with 95 % bootstrap intervals over plates."""
    p = performance.copy()
    p["true_total"], p["pred_total"] = p["true_green"] + p["true_red"], p["pred_green"] + p["pred_red"]
    p["red_fraction_error"] = p["pred_red"] / p["pred_total"] - p["true_red"] / p["true_total"]
    rng = np.random.default_rng(0)

    def mean_ci(values: pd.Series) -> str:
        values = values.dropna().to_numpy()
        boot = [rng.choice(values, len(values)).mean() for _ in range(2000)]
        return f"{values.mean():+.3f}  (95% CI {np.percentile(boot, 2.5):+.3f} to {np.percentile(boot, 97.5):+.3f})"

    lines = [f"Plates: {len(p)}, sessions: {p['plate'].str.split('_').str[0].nunique()}", ""]
    for metric in ("score", "precision", "recall", "label_accuracy"):
        lines.append(f"{metric:>16}: {p[metric].mean():.3f}")
    lines += ["", "Count error per plate, (predicted - true) / true; mean = systematic bias:"]
    for kind in ("green", "red", "total"):
        relative = (p[f"pred_{kind}"] - p[f"true_{kind}"]) / p[f"true_{kind}"].replace(0, np.nan)
        lines.append(f"{kind:>16}: mean {mean_ci(relative)}, mean |error| {relative.abs().mean():.3f}")
    lines += ["", f"Error of the red fraction red / (red + green): {mean_ci(p['red_fraction_error'])}"]
    return "\n".join(lines)


def plot(performance: pd.DataFrame) -> Figure:
    """Predicted against true colony count per plate, for both strains."""
    fig = Figure(figsize=(5.5, 5.5))
    ax = fig.subplots()
    for label, color in COLORS.items():
        ax.scatter(performance[f"true_{label}"], performance[f"pred_{label}"], s=40, color=color, label=label,
                   edgecolors="white", linewidths=1.5)
    top = performance[[f"{w}_{c}" for w in ("true", "pred") for c in COLORS]].to_numpy().max() * 1.05
    ax.plot([0, top], [0, top], color=INK, lw=1, ls="--")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="checked count", ylabel="algorithm count")
    ax.set_title("Colonies per plate (dashed = perfect)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e4e0", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main() -> None:
    names = sorted(p.stem for p in ANNOTATION_DIR.glob("*.csv"))
    if not names:
        raise SystemExit(f"No checked plates in {ANNOTATION_DIR}. Annotate some with 'semafor annotate' first.")
    print(f"Grid search on {len(names)} checked plates ...")
    results = pd.DataFrame([row for rows in Parallel(n_jobs=-1)(delayed(run_plate)(n) for n in names) for row in rows])
    results["session"] = results["plate"].str.split("_").str[0]
    RESULTS_DIR.mkdir(exist_ok=True)
    results.round(4).to_csv(RESULTS_DIR / "gridsearch.csv", index=False)

    best = best_settings(results)
    print(f"\nBest settings on all checked plates (copy into Params): {best.to_dict()}")

    sessions = results["session"].unique()
    if len(sessions) < 2:
        print("Only one session is checked, so no cross-validation: the numbers below are optimistic.")
        performance = results[(results[SETTINGS] == best).all(axis=1)]
    else:
        held_out = []
        for session in sessions:
            chosen = best_settings(results[results["session"] != session])
            rows = results[(results["session"] == session) & (results[SETTINGS] == chosen).all(axis=1)]
            held_out.append(rows)
        performance = pd.concat(held_out)
    performance.round(4).to_csv(RESULTS_DIR / "performance.csv", index=False)
    plot(performance).savefig(RESULTS_DIR / "performance.png", dpi=150)
    summary = summarise(performance)
    (RESULTS_DIR / "performance.txt").write_text(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
