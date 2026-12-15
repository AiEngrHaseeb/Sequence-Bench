#!/usr/bin/env python3
"""Phase 3 -- random split vs gene split. Project ka asli sawal.

Sirf EK cheez badalti hai: split. Model wahi ridge, data wahi.

    random  ->  1 split  per seed            ->  5 numbers
    gene    ->  5 folds per seed, average    ->  5 numbers

    python phase3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sequencebench.data import load_dataset, sequence_length  # noqa: E402
from sequencebench.encoding import flatten, one_hot  # noqa: E402
from sequencebench.metrics import spearman_per_gene  # noqa: E402
from sequencebench.splits import get_split, overlap_report  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "FC_plus_RES_withPredictions.csv"
SEEDS = [1, 2, 3, 4, 5]
N_FOLDS = 5


def run_one_seed(df, X, y, genes, split_name, seed, show_folds=True):
    """Ek seed par ek split chalao. Returns (score, leakage)."""
    folds = get_split(split_name)(df, N_FOLDS, seed)
    scores = []

    for i, (train_idx, test_idx) in enumerate(folds):
        model = RidgeCV(alphas=np.logspace(-2, 4, 25))
        model.fit(flatten(X[train_idx]), y[train_idx])
        pred = model.predict(flatten(X[test_idx]))
        rho = spearman_per_gene(y[test_idx], pred, genes[test_idx])
        scores.append(rho)

        if show_folds:
            test_genes = sorted(set(genes[test_idx]))
            shown = ", ".join(test_genes[:3]) + ("..." if len(test_genes) > 3 else "")
            print(
                f"    fold {i}: train {len(train_idx):5d}  test {len(test_idx):5d}  "
                f"genes {len(test_genes):2d} ({shown:30s})  rho {rho:.3f}"
            )

    return float(np.nanmean(scores)), overlap_report(df, folds)


def main() -> int:
    df = load_dataset(DATA_PATH, dedupe=True)
    X = one_hot(df["sequence"], sequence_length(df))
    y = df["activity"].to_numpy()
    genes = df["gene"].to_numpy()
    print(f"rows {len(df)}, genes {df['gene'].nunique()}, seeds {SEEDS}")

    summary = {}
    for split_name in ("random", "gene"):
        n_folds = len(get_split(split_name)(df, N_FOLDS, SEEDS[0]))
        print(f"\n{'=' * 78}")
        print(f"  {split_name.upper()} SPLIT  ({n_folds} fold{'s' if n_folds > 1 else ''} per seed)")
        print("=" * 78)

        scores, overlaps = [], []
        for seed in SEEDS:
            print(f"\n  seed {seed}:")
            score, overlap = run_one_seed(df, X, y, genes, split_name, seed)
            scores.append(score)
            overlaps.append(overlap)
            print(f"    {'':>52s}  seed mean  {score:.3f}")

        arr = np.array(scores)
        summary[split_name] = (arr.mean(), arr.std(ddof=1), float(np.mean(overlaps)))
        print(f"\n  >>> {split_name}: {arr.mean():.3f} +/- {arr.std(ddof=1):.3f}")

    print(f"\n{'=' * 78}")
    print(f"{'split':10s} {'rho (mean +/- sd)':>22s} {'leakage':>12s}")
    print("-" * 78)
    for name, (mean, sd, overlap) in summary.items():
        print(f"{name:10s} {mean:>14.3f} +/- {sd:.3f} {overlap:>11.1%}")

    drop = summary["random"][0] - summary["gene"][0]
    noise = max(summary["random"][1], summary["gene"][1])
    print("-" * 78)
    print(f"{'DROP':10s} {drop:>14.3f}      (shor: +/-{noise:.3f})")
    print("=" * 78)

    verdict = (
        "ASLI farq hai." if abs(drop) > 2 * noise
        else "shor ke andar hai -- asli farq NAHI."
    )
    print(f"\nDrop ({drop:+.3f}) vs shor (+/-{noise:.3f})  ->  {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())