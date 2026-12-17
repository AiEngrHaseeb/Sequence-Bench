"""Tests for the claims this benchmark makes.

These are not unit tests for their own sake. Each one pins down a property the
report asserts, so that "the group split removes overlap" is enforced by the
suite rather than trusted.

Two of them exist because of bugs that actually happened and raised nothing:

  - test_shuffling_does_not_mutate_the_source
        numpy's in-place shuffle was mutating a pandas index returned as a
        view, silently breaking the gene-to-size lookup.
  - test_per_gene_spearman_shrinks_on_small_samples
        the metric is sample-size sensitive, which made the two splits
        incomparable until it was measured and corrected for.

    python -m pytest tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sequencebench.calibration import calibrate_drops, split_offsets  # noqa: E402
from sequencebench.encoding import BASES, decode, flatten, one_hot  # noqa: E402
from sequencebench.experiment import subsample_train  # noqa: E402
from sequencebench.metrics import spearman, spearman_per_gene  # noqa: E402
from sequencebench.models import build_model  # noqa: E402
from sequencebench.splits import gene_split, overlap_report, random_split  # noqa: E402


@pytest.fixture
def toy() -> pd.DataFrame:
    """A small dataset with the same shape of problem as the real one.

    The gene count matters, not just the imbalance: with only a handful of
    genes there are too few balanced partitions for the seed to have anything
    to choose between, so this mirrors the real set's 17.
    """
    rng = np.random.default_rng(0)
    rows = []
    for gene_id, n in enumerate(
        [200, 120, 110, 90, 70, 60, 55, 50, 45, 40, 35, 30, 25, 20, 15]
    ):
        for _ in range(n):
            rows.append(
                {
                    "sequence": "".join(rng.choice(list(BASES), size=30)),
                    "gene": f"GENE{gene_id}",
                    "screen": "nodrug" if gene_id % 2 else "drugA",
                    "activity": float(rng.random()),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- encoding

def test_one_hot_shape_and_content():
    encoded = one_hot(["ACGT"], length=4)
    assert encoded.shape == (1, 4, 4)
    assert encoded.sum() == 4
    assert encoded[0, 0, 0] == 1  # A at position 0
    assert encoded[0, 3, 3] == 1  # T at position 3


def test_unknown_base_is_all_zero_not_a_guess():
    assert one_hot(["ACNT"], length=4)[0, :, 2].sum() == 0


def test_encoding_roundtrips():
    """Catches transposed axes and wrong base indices, which otherwise just
    make the score slightly worse and are never noticed."""
    for seq in ("ACGTACGTAC", "TTTTTTTTTT", "GCGCGCGCGC"):
        assert decode(one_hot([seq], length=len(seq))[0]) == seq


def test_every_position_holds_exactly_one_base():
    encoded = one_hot(["ACGTACGTAC"], length=10)
    assert encoded.sum(axis=1).max() == 1.0


def test_flatten_preserves_size():
    assert flatten(one_hot(["ACGT", "TGCA"], length=4)).shape == (2, 16)


# ------------------------------------------------------------------ splits

def test_gene_split_never_splits_a_gene(toy):
    for train_idx, test_idx in gene_split(toy, n_folds=5, seed=1):
        train_genes = set(toy["gene"].to_numpy()[train_idx])
        test_genes = set(toy["gene"].to_numpy()[test_idx])
        assert not (train_genes & test_genes)


def test_gene_split_has_zero_sequence_overlap(toy):
    """The central claim: grouping by gene removes train/test overlap."""
    assert overlap_report(toy, gene_split(toy, n_folds=5, seed=1)) == 0.0


def test_random_split_leaks_when_duplicates_exist():
    """And the control condition does leak, once a sequence appears twice."""
    rng = np.random.default_rng(1)
    seqs = ["".join(rng.choice(list(BASES), size=30)) for _ in range(200)]
    df = pd.DataFrame(
        {
            "sequence": seqs * 2,
            "gene": ["G1"] * 400,
            "screen": ["a"] * 200 + ["b"] * 200,
            "activity": rng.random(400),
        }
    )
    assert overlap_report(df, random_split(df, n_folds=5, seed=0)) > 0.5


def test_gene_folds_cover_every_row_exactly_once(toy):
    seen = np.concatenate([test for _, test in gene_split(toy, 5, 3)])
    assert sorted(seen) == list(range(len(toy)))


def test_random_split_is_a_single_holdout(toy):
    folds = random_split(toy, n_folds=5, seed=1)
    assert len(folds) == 1
    train_idx, test_idx = folds[0]
    assert len(train_idx) + len(test_idx) == len(toy)
    assert not (set(train_idx) & set(test_idx))


def test_train_and_test_are_disjoint(toy):
    for split in (random_split, gene_split):
        for train_idx, test_idx in split(toy, 5, 2):
            assert not (set(train_idx) & set(test_idx))


def test_seed_changes_the_gene_partition(toy):
    """If the seed did not move genes between folds, running five seeds on the
    gene split would be five copies of one experiment."""
    genes = toy["gene"].to_numpy()
    a = [frozenset(genes[test]) for _, test in gene_split(toy, 5, seed=1)]
    b = [frozenset(genes[test]) for _, test in gene_split(toy, 5, seed=7)]
    assert set(a) != set(b)


def test_gene_folds_stay_balanced_despite_one_huge_gene(toy):
    """One gene is ~26% of the toy data, as MED12 is ~21% of the real set.
    Naive assignment would make folds whose scores cannot be compared."""
    sizes = np.array([len(test) for _, test in gene_split(toy, 5, seed=1)])
    assert sizes.std() / sizes.mean() < 0.35


def test_shuffling_does_not_mutate_the_source(toy):
    """Regression test for a silent bug: numpy's in-place shuffle mutated a
    pandas index returned as a view, severing gene names from their counts."""
    before = toy["gene"].value_counts().to_dict()
    gene_split(toy, 5, seed=1)
    gene_split(toy, 5, seed=2)
    assert toy["gene"].value_counts().to_dict() == before


# ----------------------------------------------------------------- metrics

def test_spearman_is_rank_based_not_scale_based():
    y = np.array([0.1, 0.4, 0.2, 0.9, 0.5])
    assert spearman(y, y * 10 + 3) == pytest.approx(1.0)


def test_spearman_detects_reversed_order():
    y = np.array([0.1, 0.4, 0.2, 0.9, 0.5])
    assert spearman(y, -y) == pytest.approx(-1.0)


def test_per_gene_spearman_ignores_between_gene_offsets():
    """A model that only separates genes should not score well per gene."""
    genes = np.array(["A"] * 20 + ["B"] * 20)
    truth = np.concatenate([np.linspace(0, 1, 20), np.linspace(0, 1, 20)])
    predictions = np.where(genes == "A", 0.2, 0.8)  # only the gene mean
    assert np.isnan(spearman_per_gene(truth, predictions, genes))


def test_per_gene_spearman_shrinks_on_small_samples():
    """The artifact behind the Phase 6 correction, pinned down.

    Identical relationship, fewer rows per gene, lower score. If this ever
    stops holding, the calibration in calibration.py is no longer needed and
    the report's section 5 would need revisiting.
    """
    rng = np.random.default_rng(0)
    n = 600
    truth = rng.random(n)
    noisy = truth + rng.normal(0, 0.45, n)
    genes = np.array(["G"] * n)

    big = spearman_per_gene(truth, noisy, genes)
    smalls = [
        spearman_per_gene(truth[pick], noisy[pick], genes[pick])
        for pick in (rng.choice(n, size=25, replace=False) for _ in range(60))
    ]
    assert np.mean(smalls) < big


# ------------------------------------------------------------- experiment

def test_subsample_shrinks_train_and_is_deterministic():
    train_idx = np.arange(1000)
    quarter = subsample_train(train_idx, 0.25, seed=3)
    assert len(quarter) == 250
    assert np.array_equal(quarter, subsample_train(train_idx, 0.25, seed=3))
    assert set(quarter) <= set(train_idx)


def test_full_fraction_is_a_no_op():
    train_idx = np.arange(500)
    assert np.array_equal(subsample_train(train_idx, 1.0, seed=0), train_idx)


def test_different_seeds_pick_different_subsamples():
    train_idx = np.arange(1000)
    a = subsample_train(train_idx, 0.25, seed=1)
    b = subsample_train(train_idx, 0.25, seed=2)
    assert not np.array_equal(a, b)


# ----------------------------------------------------------------- models

@pytest.mark.parametrize("name", ["ridge", "gbt"])
def test_deterministic_models_reproduce_exactly(name, toy):
    """Ridge and GBT must give identical predictions for a given seed. The CNN
    is excluded on purpose: it does not, and the report says so."""
    X = one_hot(toy["sequence"], 30)
    y = toy["activity"].to_numpy()
    first = build_model(name, 1).fit(X, y).predict(X)
    second = build_model(name, 1).fit(X, y).predict(X)
    assert np.allclose(first, second)


@pytest.mark.parametrize("name", ["ridge", "gbt"])
def test_models_beat_a_constant_on_learnable_data(name):
    """A floor check: a model that cannot beat noise on a signal this obvious
    points at a wiring bug, not a hard problem."""
    rng = np.random.default_rng(0)
    seqs = ["".join(rng.choice(list(BASES), size=30)) for _ in range(400)]
    X = one_hot(seqs, 30)
    y = X[:, 2, 5] * 0.8 + rng.normal(0, 0.1, len(seqs))  # G at position 5
    predictions = build_model(name, 0).fit(X, y).predict(X)
    assert spearman(y, predictions) > 0.5


# ------------------------------------------------------------ calibration

def test_offset_is_the_difference_between_splits():
    reference = pd.DataFrame(
        [
            {"split": "random", "seed": 1, "score": 0.60},
            {"split": "random", "seed": 2, "score": 0.62},
            {"split": "gene", "seed": 1, "score": 0.65},
            {"split": "gene", "seed": 2, "score": 0.68},
        ]
    )
    offsets = split_offsets(reference)
    assert offsets.loc[1] == pytest.approx(0.05)
    assert offsets.loc[2] == pytest.approx(0.06)


def test_calibration_adds_the_offset_to_the_raw_drop():
    scores = pd.DataFrame(
        [
            {"model": "m", "split": "random", "seed": 1, "score": 0.40},
            {"model": "m", "split": "gene", "seed": 1, "score": 0.39},
            {"model": "m", "split": "random", "seed": 2, "score": 0.42},
            {"model": "m", "split": "gene", "seed": 2, "score": 0.41},
        ]
    )
    offsets = pd.Series({1: 0.05, 2: 0.05}, name="offset")
    out = calibrate_drops(scores, offsets).iloc[0]
    assert out["raw_drop"] == pytest.approx(0.01)
    assert out["calibrated_drop"] == pytest.approx(0.06)
    assert out["seeds_dropping"] == 2
