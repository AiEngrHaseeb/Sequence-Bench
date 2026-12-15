"""Loading, cleaning and auditing the CRISPR guide-activity dataset.

Design note
-----------
Leakage control starts here, not in the split layer. The raw file contains the
same guide sequence several times (once per drug screen), so *any* random split
can put identical sequences on both sides. We therefore collapse duplicates
before anything else -- but we expose it as a switch (`dedupe`) rather than a
hidden cleanup step, because "how does dataset overlap change our conclusions?"
is one of the research questions. You can only answer it if overlap is a
variable you control.

Azimuth's published predictions are carried along as a *reference column*, never
as a feature. Keeping them lets us compare against the established tool at the
end; letting a model see them would hand it the answer. The separation is
structural: the encoder only ever reads `sequence`, so there is no path by which
this column can reach a model by accident.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = {
    "30mer": "sequence",
    "Target gene": "gene",
    "drug": "screen",
    "score_drug_gene_rank": "activity",
    "Percent Peptide": "percent_peptide",
    "Amino Acid Cut position": "cut_position",
    "predictions": "azimuth_prediction",
}

# Columns no model may ever consume as input.
#
# `azimuth_prediction` is the output of a model that was trained on this same
# data. As a feature it would simply be the target in disguise. As a *reference*
# it is useful -- but note it is an in-sample number for these rows, so it is
# not comparable to our held-out scores without saying so.
REFERENCE_ONLY = ("azimuth_prediction",)


@dataclass
class DatasetAudit:
    """What the data looks like before we model it."""

    n_rows: int
    n_unique_sequences: int
    n_duplicate_rows: int
    n_genes: int
    n_screens: int
    rows_per_gene: dict[str, int] = field(default_factory=dict)
    rows_per_screen: dict[str, int] = field(default_factory=dict)
    largest_gene_share: float = 0.0
    sequences_in_multiple_genes: int = 0

    def summary(self) -> str:
        lines = [
            f"rows                     {self.n_rows}",
            f"unique sequences         {self.n_unique_sequences}",
            f"duplicate rows           {self.n_duplicate_rows}",
            f"genes                    {self.n_genes}",
            f"screens                  {self.n_screens}",
            f"largest gene share       {self.largest_gene_share:.1%}",
            f"seqs spanning >1 gene    {self.sequences_in_multiple_genes}",
        ]
        return "\n".join(lines)


def audit(df: pd.DataFrame) -> DatasetAudit:
    """Measure the overlap and imbalance that make honest splitting necessary."""
    per_gene = df["gene"].value_counts()
    seq_gene_counts = df.groupby("sequence")["gene"].nunique()
    return DatasetAudit(
        n_rows=len(df),
        n_unique_sequences=int(df["sequence"].nunique()),
        n_duplicate_rows=int(len(df) - df["sequence"].nunique()),
        n_genes=int(df["gene"].nunique()),
        n_screens=int(df["screen"].nunique()),
        rows_per_gene=per_gene.to_dict(),
        rows_per_screen=df["screen"].value_counts().to_dict(),
        largest_gene_share=float(per_gene.iloc[0] / len(df)) if len(df) else 0.0,
        sequences_in_multiple_genes=int((seq_gene_counts > 1).sum()),
    )


def load_dataset(path: str | Path, dedupe: bool = True) -> pd.DataFrame:
    """Load the Azimuth guide-activity table into a tidy frame.

    Returns columns: sequence, gene, screen, activity, percent_peptide,
    cut_position, azimuth_prediction (reference only), n_measurements.

    Parameters
    ----------
    dedupe
        Collapse rows that share a sequence into one row whose activity is the
        mean of its measurements. ``False`` keeps the raw rows, which is how you
        reproduce the optimistic (leaky) numbers on a random split.
    """
    raw = pd.read_csv(path)
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"dataset is missing expected columns: {sorted(missing)}")

    df = raw[list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS)
    df = df.dropna(subset=["sequence", "gene", "activity"]).reset_index(drop=True)
    df["sequence"] = df["sequence"].str.upper().str.strip()

    # Guard: the whole group-split story assumes a sequence belongs to one gene.
    spanning = df.groupby("sequence")["gene"].nunique()
    if (spanning > 1).any():
        n = int((spanning > 1).sum())
        raise ValueError(
            f"{n} sequences map to more than one gene; grouping by gene would "
            "not remove their overlap. Inspect before continuing."
        )

    if dedupe:
        df = (
            df.groupby("sequence", as_index=False)
            .agg(
                gene=("gene", "first"),
                screen=("screen", lambda s: s.iloc[0] if s.nunique() == 1 else "multi"),
                activity=("activity", "mean"),
                percent_peptide=("percent_peptide", "mean"),
                cut_position=("cut_position", "mean"),
                azimuth_prediction=("azimuth_prediction", "mean"),
                n_measurements=("activity", "size"),
            )
            .reset_index(drop=True)
        )
    else:
        df["n_measurements"] = 1

    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Columns a model is allowed to see. Used to assert the separation holds."""
    return [c for c in df.columns if c not in REFERENCE_ONLY]


def sequence_length(df: pd.DataFrame) -> int:
    lengths = df["sequence"].str.len().unique()
    if len(lengths) != 1:
        raise ValueError(f"expected one sequence length, found {sorted(lengths)}")
    return int(lengths[0])


def subsample(
    df: pd.DataFrame, fraction: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Take a random fraction of the rows (used to shrink the *training* set only)."""
    if fraction >= 1.0:
        return df
    n = max(2, int(round(len(df) * fraction)))
    idx = rng.choice(len(df), size=n, replace=False)
    return df.iloc[np.sort(idx)].reset_index(drop=True)
