#!/usr/bin/env python3
"""Phase 8 -- dataset overlap as a grid factor, not a footnote.

The central problem names three things that might change our conclusions:
evaluation splits, training-set size, and **dataset overlap**. The first two
have been grid axes since Phase 5. The third had only been measured once, for
one model, in passing.

This runs the raw (non-deduplicated) dataset through the same grid machinery,
so overlap becomes a factor like any other. The raw file holds 931 rows that
repeat a sequence measured in another drug screen, which a random split can
place on both sides.

It also tests the capacity story on a second axis. If higher-capacity models
exploit leakage more -- which is what Phase 6 found for gene hold-out -- then
duplicates should help them more too.

Results append to the same results/runs.csv, distinguished by the `dataset`
column.

    python phase8.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sequencebench.data import audit, load_dataset  # noqa: E402
from sequencebench.experiment import build_grid, run_grid  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "FC_plus_RES_withPredictions.csv"
RESULTS_PATH = ROOT / "results" / "runs.csv"

MODELS = ["ridge", "gbt", "cnn"]
SEEDS = [1, 2, 3, 4, 5]
N_FOLDS = 5
METRIC = "spearman_per_gene"
WIDTH = 74


def main() -> int:
    datasets = {
        "deduped": load_dataset(DATA_PATH, dedupe=True),
        "raw": load_dataset(DATA_PATH, dedupe=False),
    }
    for name, frame in datasets.items():
        print(f"[{name}] rows {len(frame)}, duplicates {audit(frame).n_duplicate_rows}")

    # Only the random split is run on the raw data: the point is what exact
    # duplicates do to a conventional comparison. Under a gene split every copy
    # of a sequence belongs to the same gene and lands on the same side anyway,
    # so there is nothing for duplicates to leak.
    specs = build_grid(
        datasets={"raw": datasets["raw"]},
        models=MODELS,
        splits=["random"],
        fractions=[1.0],
        seeds=SEEDS,
    )
    print(f"\nrunning {len(specs)} cells on the raw dataset\n")
    run_grid(datasets, specs, N_FOLDS, RESULTS_PATH)

    runs = pd.read_csv(RESULTS_PATH)
    full = runs[np.isclose(runs.fraction, 1.0) & (runs.split == "random")]
    per_seed = full.groupby(["dataset", "model", "seed"], as_index=False).agg(
        score=(METRIC, "mean"), overlap=("test_overlap", "mean")
    )

    print(f"\n{'=' * WIDTH}")
    print("  WHAT EXACT DUPLICATES BUY EACH MODEL  (random split, full data)")
    print("=" * WIDTH)
    print(f"{'model':8s} {'deduped':>16s} {'raw':>16s} {'gain (paired)':>18s} {'signs':>7s}")
    print("-" * WIDTH)

    for model in MODELS:
        panel = per_seed[per_seed.model == model]
        wide = panel.pivot(index="seed", columns="dataset", values="score")
        if "raw" not in wide or "deduped" not in wide:
            continue
        gain = wide["raw"] - wide["deduped"]
        print(
            f"{model:8s} {wide['deduped'].mean():>10.3f} ±{wide['deduped'].std(ddof=1):.3f} "
            f"{wide['raw'].mean():>10.3f} ±{wide['raw'].std(ddof=1):.3f} "
            f"{gain.mean():>+12.3f} ±{gain.std(ddof=1):.3f} "
            f"{int((gain > 0).sum())}/{len(gain)}"
        )

    overlaps = per_seed.groupby("dataset")["overlap"].mean()
    print("-" * WIDTH)
    for dataset, value in overlaps.items():
        print(f"  measured train/test sequence overlap, {dataset:8s}: {value:.1%}")
    print("=" * WIDTH)
    print(
        "\n  'gain' is what a model picks up purely from exact duplicates being\n"
        "  allowed on both sides of the split. Compare with the calibrated gene\n"
        "  hold-out drops from phase6.py: duplicates are the smaller of the two\n"
        "  leakage channels, and grouping by gene closes both."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
