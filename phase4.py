#!/usr/bin/env python3
"""Phase 4 -- does the drop grow with model capacity?

Phase 3 found no drop under the gene split for ridge. The explanation was that
a linear model has nowhere to memorise gene-specific patterns, so holding out a
gene costs it nothing. That predicts higher-capacity models should behave
differently: they have room to exploit the leakage a random split allows, and
should therefore fall further when it is removed.

This runs the exact Phase 3 comparison for all three models.

    python phase4.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sequencebench.data import load_dataset, sequence_length  # noqa: E402
from sequencebench.encoding import one_hot  # noqa: E402
from sequencebench.metrics import spearman_per_gene  # noqa: E402
from sequencebench.models import MODELS, build_model  # noqa: E402
from sequencebench.splits import get_split  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "FC_plus_RES_withPredictions.csv"
SEEDS = [1, 2, 3, 4, 5]
N_FOLDS = 5


def run_seed(X, y, genes, df, model_name, split_name, seed) -> float:
    """One model, one split, one seed. Folds averaged into a single number."""
    scores = []
    for train_idx, test_idx in get_split(split_name)(df, N_FOLDS, seed):
        model = build_model(model_name, seed)
        model.fit(X[train_idx], y[train_idx])
        pred = np.asarray(model.predict(X[test_idx]), dtype=np.float64)
        scores.append(spearman_per_gene(y[test_idx], pred, genes[test_idx]))
    return float(np.nanmean(scores))


def main() -> int:
    df = load_dataset(DATA_PATH, dedupe=True)
    X = one_hot(df["sequence"], sequence_length(df))
    y = df["activity"].to_numpy()
    genes = df["gene"].to_numpy()
    print(f"rows {len(df)}, genes {df['gene'].nunique()}, seeds {SEEDS}\n")

    results = {}
    for model_name in MODELS:
        print(f"{'=' * 70}\n  {model_name.upper()}\n{'=' * 70}")
        for split_name in ("random", "gene"):
            started = time.perf_counter()
            scores = np.array(
                [run_seed(X, y, genes, df, model_name, split_name, s) for s in SEEDS]
            )
            results[(model_name, split_name)] = scores
            print(
                f"  {split_name:7s}: "
                + "  ".join(f"{v:.3f}" for v in scores)
                + f"   ->  {scores.mean():.3f} +/- {scores.std(ddof=1):.3f}"
                + f"   ({time.perf_counter() - started:.0f}s)"
            )
        print()

    print("=" * 78)
    print(f"{'model':8s} {'random':>16s} {'gene':>16s} {'drop (paired)':>18s} {'signs':>8s}")
    print("-" * 78)
    for model_name in MODELS:
        rnd = results[(model_name, "random")]
        gen = results[(model_name, "gene")]

        # Paired comparison: both splits ran on the SAME seeds, so the per-seed
        # difference is the right unit. Comparing the two means against their
        # separate spreads throws that pairing away and understates the signal.
        diffs = rnd - gen
        n_positive = int((diffs > 0).sum())

        print(
            f"{model_name:8s} {rnd.mean():>9.3f} +/-{rnd.std(ddof=1):.3f} "
            f"{gen.mean():>9.3f} +/-{gen.std(ddof=1):.3f} "
            f"{diffs.mean():>+11.3f} +/-{diffs.std(ddof=1):.3f} "
            f"{n_positive:>5d}/{len(diffs)}"
        )
    print("=" * 78)
    print("  'signs' = how many seeds showed a drop. 5/5 means every single run")
    print("  dropped, which is evidence even when the size is noisy.")

    print("\nRanking on each split (best first):")
    for split_name in ("random", "gene"):
        order = sorted(MODELS, key=lambda m: -results[(m, split_name)].mean())
        line = "  >  ".join(
            f"{m} {results[(m, split_name)].mean():.3f}" for m in order
        )
        print(f"  {split_name:7s}: {line}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
