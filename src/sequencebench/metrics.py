"""Scoring.

Spearman headline metric hai kyunki model jo faisla support karta hai woh
ranking ka hai -- "pehle kaunsi guide test karun?" -- exact value ka nahi.
Azimuth ne bhi yahi report kiya tha, to humare numbers reference se compare
ho sakte hain.

Do flavours nikalte hain, aur inka farq ahem hai:

pooled
    Poore held-out fold par Spearman. Padhne mein aasan, lekin jab fold mein
    kai genes hon to model ko thoda inaam sirf *genes* alag pehchanne ka mil
    jata hai, na ki ek gene ke *andar* guides sahi lagane ka.
per_gene
    Har gene ke andar Spearman, phir average. Yeh researcher ke asli sawal se
    match karta hai, isliye yahi primary metric hai.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

MIN_GENE_ROWS = 10


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman, or NaN where it is undefined.

    A constant input has no ranking, so the correlation does not exist. Caught
    with peak-to-peak rather than the standard deviation, which can be a tiny
    non-zero float for values that are equal in every way that matters.
    """
    if len(y_true) < 3 or np.ptp(y_pred) == 0 or np.ptp(y_true) == 0:
        return float("nan")
    return float(stats.spearmanr(y_true, y_pred).statistic)


def spearman_per_gene(
    y_true: np.ndarray, y_pred: np.ndarray, genes: np.ndarray
) -> float:
    """Har gene ke andar Spearman ka average (sirf un genes par jinke paas
    kaafi rows hain)."""
    scores = []
    for gene in np.unique(genes):
        mask = genes == gene
        if mask.sum() < MIN_GENE_ROWS:
            continue
        value = spearman(y_true[mask], y_pred[mask])
        if not np.isnan(value):
            scores.append(value)
    return float(np.mean(scores)) if scores else float("nan")


def score_all(
    y_true: np.ndarray, y_pred: np.ndarray, genes: np.ndarray
) -> dict[str, float]:
    residual = y_true - y_pred
    return {
        "spearman_per_gene": spearman_per_gene(y_true, y_pred, genes),
        "spearman_pooled": spearman(y_true, y_pred),
        "pearson": float(np.corrcoef(y_true, y_pred)[0, 1])
        if np.std(y_pred) > 0
        else float("nan"),
        "rmse": float(np.sqrt(np.mean(residual**2))),
    }
