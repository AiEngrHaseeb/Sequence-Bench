#!/usr/bin/env python3
"""Phase 5 -- learning curves. Which model wins when labels are scarce? (RQ3)

Lab measurements are expensive, so "which model is best" is really "which model
is best at the amount of data I actually have". This runs the full grid:

    3 models x 2 splits x 4 fractions x 5 seeds  =  120 cells

Only the training set shrinks; the test fold stays whole, so every point on a
curve is measured against the same exam.

Results are appended to results/runs.csv as they are produced, and the run
resumes from there if interrupted.

    python phase5.py            # run (or resume) the grid, then summarise
    python phase5.py --summary  # just re-read runs.csv and summarise
    python phase5.py --fresh    # discard runs.csv and start over
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sequencebench.data import load_dataset  # noqa: E402
from sequencebench.experiment import build_grid, run_grid  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "FC_plus_RES_withPredictions.csv"
RESULTS_PATH = ROOT / "results" / "runs.csv"

MODELS = ["ridge", "gbt", "cnn"]
SPLITS = ["random", "gene"]
FRACTIONS = [0.1, 0.25, 0.5, 1.0]
SEEDS = [1, 2, 3, 4, 5]
N_FOLDS = 5
METRIC = "spearman_per_gene"
PRIMARY_DATASET = "deduped"


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Average folds within a seed first, then report mean and spread over seeds.

    Averaging folds first means a seed counts once however many folds it had,
    so the spread we report is the seed-to-seed spread -- the thing RQ4 asks
    about -- and not a mix of the two.
    """
    # Phase 8 appends raw-dataset rows to the same file; headline numbers are
    # always the deduplicated variant.
    runs = runs[runs["dataset"] == PRIMARY_DATASET]

    per_seed = runs.groupby(
        ["model", "split", "fraction", "seed"], as_index=False
    ).agg(score=(METRIC, "mean"))

    return (
        per_seed.groupby(["model", "split", "fraction"], as_index=False)
        .agg(mean=("score", "mean"), sd=("score", "std"), n=("score", "size"))
        .fillna({"sd": 0.0})
    )


def print_curves(summary: pd.DataFrame) -> None:
    for split in SPLITS:
        print(f"\n{'=' * 72}")
        print(f"  LEARNING CURVES -- {split} split   (Spearman rho, within gene)")
        print("=" * 72)
        header = "  ".join(f"{int(f * 100):>12d}%" for f in FRACTIONS)
        print(f"{'model':8s} {header}")
        print("-" * 72)

        for model in MODELS:
            cells = []
            for fraction in FRACTIONS:
                row = summary[
                    (summary.model == model)
                    & (summary.split == split)
                    & np.isclose(summary.fraction, fraction)
                ]
                cells.append(
                    f"{row['mean'].iloc[0]:>7.3f}+/-{row['sd'].iloc[0]:.3f}"
                    if len(row)
                    else f"{'-':>13s}"
                )
            print(f"{model:8s} " + "  ".join(cells))


def print_retention(summary: pd.DataFrame) -> None:
    """Share of each model's full-data score that survives at every fraction.

    Reading across a row shows how fast a model gives up its performance as
    labels are taken away -- which is the practical form of RQ3: not "who is
    best", but "who is best at the amount of data I actually have".
    """
    width = 72
    print(f"\n{'=' * width}")
    print("  DATA EFFICIENCY")
    print("  rho  = Spearman at that training fraction")
    print("  kept = that rho as a share of the SAME row's 100% rho (its ceiling)")
    print("=" * width)

    prefix = f"{'model':8s} {'split':8s} "
    labels = "  ".join(f"{f'{int(f * 100)}% labels':^12s}" for f in FRACTIONS)
    units = "  ".join(f"{'rho':>5s} {'kept':>6s}" for _ in FRACTIONS)
    print(" " * len(prefix) + labels)
    print(prefix + units)
    print("-" * width)

    for model in MODELS:
        for split in SPLITS:
            panel = summary[(summary.model == model) & (summary.split == split)]
            full = panel[np.isclose(panel.fraction, 1.0)]
            if not len(full):
                continue
            ceiling = full["mean"].iloc[0]

            cells = []
            for fraction in FRACTIONS:
                row = panel[np.isclose(panel.fraction, fraction)]
                if not len(row) or not ceiling:
                    cells.append(f"{'-':>12s}")
                    continue
                score = row["mean"].iloc[0]
                cells.append(f"{score:>5.3f} {score / ceiling:>6.0%}")
            print(f"{model:8s} {split:8s} " + "  ".join(cells))

    print("-" * width)
    print("  Each row is normalised against its own last column, so 'kept' is")
    print("  always 100% there. Compare a model's two rows to see how much more")
    print("  data-efficient the random split makes it look.")


def main() -> int:
    summary_only = "--summary" in sys.argv
    fresh = "--fresh" in sys.argv

    if not summary_only:
        if fresh and RESULTS_PATH.exists():
            RESULTS_PATH.unlink()

        datasets = {"deduped": load_dataset(DATA_PATH, dedupe=True)}
        specs = build_grid(datasets, MODELS, SPLITS, FRACTIONS, SEEDS)
        print(f"grid: {len(specs)} cells -> {RESULTS_PATH}\n")
        run_grid(datasets, specs, N_FOLDS, RESULTS_PATH)

    if not RESULTS_PATH.exists():
        print(f"no results at {RESULTS_PATH}")
        return 1

    runs = pd.read_csv(RESULTS_PATH)
    summary = summarise(runs)
    print_curves(summary)
    print_retention(summary)

    out = RESULTS_PATH.with_name("summary.csv")
    summary.to_csv(out, index=False)
    print(f"\nsummary written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
