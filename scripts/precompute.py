"""Counts every plate once and writes the results the demo reads.

The demo shows stored results, so this is the only place the algorithm runs. Re-run it after
changing the algorithm, or when new plates arrive.

Usage: uv run python scripts/precompute.py [PLATE ...]      (no names: every plate)
       uv run python scripts/precompute.py --jobs 6
"""

import os

# BLAS threads must be limited before numpy is imported anywhere, or the limit is ignored and
# parallel jobs fight each other for cores (see internal.md, "what went wrong").
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import time

import pandas as pd
from joblib import Parallel, delayed

from semafor import count_colonies, load_plate
from semafor.paths import COLONY_DIR, COUNTS_CSV, PLATE_DIR


def one(name: str) -> dict:
    """Counts one plate and writes ``results/colonies/<plate>.csv``."""
    start = time.time()
    colonies = count_colonies(load_plate(PLATE_DIR / f"{name}.png"))
    COLONY_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["x", "y", "radius", "label", "log_ratio", "signal"]
    colonies[[c for c in columns if c in colonies]].round(3).to_csv(COLONY_DIR / f"{name}.csv", index=False)
    counts = colonies["label"].value_counts()
    return {"plate": name, "total": len(colonies), "green": int(counts.get("green", 0)),
            "red": int(counts.get("red", 0)), "ambiguous": int(counts.get("ambiguous", 0)),
            "seconds": round(time.time() - start, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plates", nargs="*", help="plate names; default is every plate")
    parser.add_argument("--jobs", type=int, default=6, help="plates counted at once")
    arguments = parser.parse_args()
    names = arguments.plates or sorted(path.stem for path in PLATE_DIR.glob("*.png"))
    print(f"counting {len(names)} plates on {arguments.jobs} cores")
    rows = Parallel(n_jobs=arguments.jobs, verbose=5)(delayed(one)(name) for name in names)
    table = pd.DataFrame(rows).sort_values("plate")
    COUNTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(COUNTS_CSV, index=False)
    print(table.to_string(index=False))
    print(f"\n{len(table)} plates, {table.total.sum()} colonies, "
          f"slowest {table.seconds.max():.0f} s, total {table.seconds.sum() / 60:.0f} min of cpu")


if __name__ == "__main__":
    main()
