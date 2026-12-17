#!/usr/bin/env python3
"""Phase 7 -- the report figures.

Four figures, in the order the argument runs:

  1. the correction      what honest evaluation actually costs each model
  2. the metric artifact why that correction was necessary
  3. learning curves     why "which model is best" has no single answer
  4. trust cards         what a researcher should take away

Needs results/runs.csv from phase5.py.

    python phase7.py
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
from sequencebench.figures import (  # noqa: E402
    build_trust_cards,
    figure_artifact,
    figure_correction,
    figure_learning_curves,
    figure_trust_cards,
    measure_artifact,
)
from sequencebench.splits import get_split  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "FC_plus_RES_withPredictions.csv"
RESULTS_PATH = ROOT / "results" / "runs.csv"
FIGURE_DIR = ROOT / "results" / "figures"

SPLITS = ["random", "gene"]
SEEDS = [1, 2, 3, 4, 5]
N_FOLDS = 5
METRIC = "spearman_per_gene"
PRIMARY_DATASET = "deduped"

ADVICE = {
    "ridge": "You have a few hundred\nlabels, or need to read\nthe model's rules.",
    "gbt": "You have thousands of\nlabels. Best honest score\nhere by a clear margin.",
    "cnn": "Not on this dataset —\nlast at every size, and\nhurt most by leakage.",
}


def rows_per_gene(df: pd.DataFrame, split: str, seed: int = 1) -> float:
    """Mean number of rows a single gene contributes to a test fold.

    This is the quantity the metric actually sees per gene, which is what
    Figure 2 puts on its x axis. Under the gene split a tested gene brings all
    of its rows; under the random split it brings about a fifth of them.
    """
    genes = df["gene"].to_numpy()
    counts: list[int] = []
    for _, test_idx in get_split(split)(df, N_FOLDS, seed):
        in_test = genes[test_idx]
        counts.extend(int((in_test == gene).sum()) for gene in np.unique(in_test))
    return float(np.mean(counts))


def main() -> int:
    if not RESULTS_PATH.exists():
        print(f"no results at {RESULTS_PATH}; run phase5.py first")
        return 1

    df = load_dataset(DATA_PATH, dedupe=True)
    runs = pd.read_csv(RESULTS_PATH)
    runs = runs[runs["dataset"] == PRIMARY_DATASET]

    per_seed = runs.groupby(
        ["model", "split", "fraction", "seed"], as_index=False
    ).agg(score=(METRIC, "mean"))
    summary = (
        per_seed.groupby(["model", "split", "fraction"], as_index=False)
        .agg(mean=("score", "mean"), sd=("score", "std"))
        .fillna({"sd": 0.0})
    )

    reference = reference_table(df, SPLITS, SEEDS, N_FOLDS)
    offsets = split_offsets(reference)
    full = per_seed[np.isclose(per_seed.fraction, 1.0)]
    drops = calibrate_drops(full[["model", "split", "seed", "score"]], offsets)

    print("measuring the metric's response to sample size...")
    artifact = measure_artifact(df)
    print(artifact.round(3).to_string(index=False))

    written = [
        figure_correction(drops, float(offsets.mean()),
                          FIGURE_DIR / "fig1_correction.png"),
        figure_artifact(artifact,
                        rows_per_gene(df, "random"),
                        rows_per_gene(df, "gene"),
                        FIGURE_DIR / "fig2_metric_artifact.png"),
        figure_learning_curves(summary, FIGURE_DIR / "fig3_learning_curves.png"),
        figure_trust_cards(build_trust_cards(summary, drops), ADVICE,
                           FIGURE_DIR / "fig4_trust_cards.png"),
    ]

    print("\nfigures written:")
    for path in written:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
