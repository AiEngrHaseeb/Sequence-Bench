"""Measuring the metric itself, using a frozen predictor as a control.

The problem this solves
-----------------------
Per-gene Spearman is not comparable across our two splits, and the dataset's
own Azimuth column proves it. Azimuth is never trained here -- its predictions
are a fixed column -- yet it scores noticeably higher on the gene split than on
the random one. Identical predictions, identical data, different number.

The cause is how many rows of each gene land in a test fold:

    random split  ->  every gene contributes ~1/5 of its rows  (~51 rows)
    gene split    ->  a gene in the test fold contributes ALL of its rows

Per-gene Spearman shrinks on smaller samples, so the random split is measured
with a systematic handicap. On top of that, the gene split weights each fold
equally regardless of how many genes it holds, so a single-gene fold (MED12,
the easiest gene here) carries a full fifth of the score.

The fix
-------
A predictor that cannot learn makes an ideal control: any movement in its score
between two splits is measurement, by construction. So we measure that offset
and subtract it from the model comparisons.

    offset = azimuth(gene) - azimuth(random)      <- pure artifact
    true drop = (random - gene) + offset

This does not make the two splits identical -- it makes the comparison between
them interpretable, and it states the correction instead of hiding it.

Caveat worth carrying into any write-up: Azimuth was fitted on this dataset, so
its absolute score here is in-sample and must never be read as a held-out
result. It is used here only for the *difference* between splits, which is what
makes it a valid control even though its level is inflated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import spearman_per_gene
from .splits import get_split

REFERENCE_COLUMN = "azimuth_prediction"


def reference_score(df: pd.DataFrame, split: str, seed: int, n_folds: int = 5) -> float:
    """Score the frozen reference predictions on one split's test folds."""
    if REFERENCE_COLUMN not in df.columns:
        raise KeyError(f"dataset has no '{REFERENCE_COLUMN}' column")

    activity = df["activity"].to_numpy(dtype=np.float64)
    reference = df[REFERENCE_COLUMN].to_numpy(dtype=np.float64)
    genes = df["gene"].to_numpy()

    scores = [
        spearman_per_gene(activity[test_idx], reference[test_idx], genes[test_idx])
        for _, test_idx in get_split(split)(df, n_folds, seed)
    ]
    return float(np.nanmean(scores))


def reference_table(
    df: pd.DataFrame, splits: list[str], seeds: list[int], n_folds: int = 5
) -> pd.DataFrame:
    """One reference score per (split, seed)."""
    return pd.DataFrame(
        [
            {
                "split": split,
                "seed": seed,
                "score": reference_score(df, split, seed, n_folds),
            }
            for split in splits
            for seed in seeds
        ]
    )


def split_offsets(
    reference: pd.DataFrame, baseline: str = "random", other: str = "gene"
) -> pd.Series:
    """Per-seed measurement offset: how much `other` flatters over `baseline`.

    Indexed by seed, so it can be subtracted from a model's per-seed drop
    without breaking the pairing.
    """
    wide = reference.pivot(index="seed", columns="split", values="score")
    return (wide[other] - wide[baseline]).rename("offset")


def calibrate_drops(
    model_scores: pd.DataFrame, offsets: pd.Series, baseline: str = "random",
    other: str = "gene",
) -> pd.DataFrame:
    """Turn raw per-seed scores into raw and calibrated drops.

    `model_scores` needs columns: model, split, seed, score.
    """
    rows = []
    for model, panel in model_scores.groupby("model"):
        wide = panel.pivot(index="seed", columns="split", values="score")
        if baseline not in wide or other not in wide:
            continue

        raw = wide[baseline] - wide[other]
        calibrated = raw + offsets.reindex(raw.index)

        rows.append(
            {
                "model": model,
                f"{baseline}_mean": float(wide[baseline].mean()),
                f"{other}_mean": float(wide[other].mean()),
                "raw_drop": float(raw.mean()),
                "raw_drop_sd": float(raw.std(ddof=1)),
                "calibrated_drop": float(calibrated.mean()),
                "calibrated_drop_sd": float(calibrated.std(ddof=1)),
                "seeds_dropping": int((calibrated > 0).sum()),
                "n_seeds": int(len(calibrated)),
            }
        )
    return pd.DataFrame(rows)
