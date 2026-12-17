#!/usr/bin/env python3
"""Phase 6 -- the Azimuth reference, and what it reveals about the metric.

Two things happen here, and the second matters more than the first.

1. We finally use the Azimuth predictions that were kept out of the features
   from day one, as a reference point for our own models.

2. In doing so we discover that per-gene Spearman is not comparable across our
   two splits -- and Azimuth, being a frozen predictor, proves it and lets us
   correct for it. See calibration.py for the mechanism.

The correction changes the Phase 3 and Phase 4 conclusions, so it is reported
here in full rather than quietly applied.

    python phase6.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sequencebench.calibration import (  # noqa: E402
    calibrate_drops,
    reference_table,
    split_offsets,
)
from sequencebench.data import load_dataset  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "FC_plus_RES_withPredictions.csv"
RESULTS_PATH = ROOT / "results" / "runs.csv"

MODELS = ["ridge", "gbt", "cnn"]
SPLITS = ["random", "gene"]
SEEDS = [1, 2, 3, 4, 5]
N_FOLDS = 5
METRIC = "spearman_per_gene"
PRIMARY_DATASET = "deduped"
WIDTH = 78


def main() -> int:
    df = load_dataset(DATA_PATH, dedupe=True)
    print(f"rows {len(df)}, reference predictions missing: "
          f"{int(df['azimuth_prediction'].isna().sum())}\n")

    # --- 1. The reference, scored on both splits --------------------------
    reference = reference_table(df, SPLITS, SEEDS, N_FOLDS)
    offsets = split_offsets(reference)

    print("=" * WIDTH)
    print("  THE REFERENCE AS A MEASUREMENT CONTROL")
    print("=" * WIDTH)
    for split in SPLITS:
        scores = reference[reference.split == split]["score"].to_numpy()
        print(
            f"  azimuth  {split:7s}: "
            + "  ".join(f"{v:.3f}" for v in scores)
            + f"   ->  {scores.mean():.3f} +/- {scores.std(ddof=1):.3f}"
        )

    print(
        f"\n  offset (gene - random) = {offsets.mean():+.3f} +/- {offsets.std(ddof=1):.3f}"
        "\n\n  Azimuth is never trained here: its predictions are a fixed column."
        "\n  So this offset cannot be learning or leakage. It is the metric"
        "\n  itself, flattering the gene split, and every model inherits it."
    )

    if not RESULTS_PATH.exists():
        print(f"\nNo grid results at {RESULTS_PATH}; run phase5.py first.")
        return 1

    # --- 2. Our models, raw and calibrated --------------------------------
    runs = pd.read_csv(RESULTS_PATH)
    runs = runs[runs["dataset"] == PRIMARY_DATASET]
    full = runs[np.isclose(runs.fraction, 1.0)]
    per_seed = full.groupby(["model", "split", "seed"], as_index=False).agg(
        score=(METRIC, "mean")
    )
    drops = calibrate_drops(per_seed, offsets).set_index("model")

    print(f"\n{'=' * WIDTH}")
    print("  DROP FROM RANDOM TO GENE SPLIT, BEFORE AND AFTER CALIBRATION")
    print("=" * WIDTH)
    print(
        f"{'model':8s} {'random':>8s} {'gene':>8s} "
        f"{'raw drop':>16s} {'calibrated drop':>20s} {'signs':>7s}"
    )
    print("-" * WIDTH)
    for model in MODELS:
        if model not in drops.index:
            continue
        r = drops.loc[model]
        print(
            f"{model:8s} {r['random_mean']:>8.3f} {r['gene_mean']:>8.3f} "
            f"{r['raw_drop']:>+10.3f} +/-{r['raw_drop_sd']:.3f} "
            f"{r['calibrated_drop']:>+14.3f} +/-{r['calibrated_drop_sd']:.3f} "
            f"{int(r['seeds_dropping'])}/{int(r['n_seeds'])}"
        )
    print("-" * WIDTH)
    print(
        "  raw drop        = random - gene, as measured\n"
        "  calibrated drop = raw drop + the reference's offset\n"
        "  signs           = seeds whose calibrated drop is positive"
    )

    # --- 3. Levels, with the in-sample warning attached -------------------
    ours = per_seed.groupby(["model", "split"], as_index=False).agg(
        mean=("score", "mean"), sd=("score", "std")
    )

    print(f"\n{'=' * WIDTH}")
    print("  SCORE LEVELS  (full training data)")
    print("=" * WIDTH)
    print(f"{'model':10s} {'random split':>18s} {'gene split':>18s}   {'evaluation':<14s}")
    print("-" * WIDTH)
    for model in MODELS:
        cells = []
        for split in SPLITS:
            row = ours[(ours.model == model) & (ours.split == split)]
            cells.append(
                f"{row['mean'].iloc[0]:>11.3f} +/-{row['sd'].iloc[0]:.3f}"
                if len(row) else f"{'-':>18s}"
            )
        print(f"{model:10s} {cells[0]} {cells[1]}   held out")

    print("-" * WIDTH)
    cells = []
    for split in SPLITS:
        s = reference[reference.split == split]["score"].to_numpy()
        cells.append(f"{s.mean():>11.3f} +/-{s.std(ddof=1):.3f}")
    print(f"{'azimuth':10s} {cells[0]} {cells[1]}   IN-SAMPLE")
    print("=" * WIDTH)
    print(
        "\n  Azimuth was fitted on this dataset, so its level is in-sample and is\n"
        "  NOT a held-out result. Use it for the split-to-split offset above,\n"
        "  which is what makes it a valid control, never as a model to beat."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
