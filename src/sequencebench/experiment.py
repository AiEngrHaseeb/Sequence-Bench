"""The experiment grid: model x split x training-fraction x seed.

Up to Phase 4 each phase had its own small script, which was fine at a handful
of runs. At 120 cells it is not: the grid needs to be a thing the code knows
about, so results can be written as they are produced and a run that dies
halfway can pick up where it stopped.

Three rules keep the comparison honest, and all three are enforced here rather
than left to the caller:

1. The test fold is never subsampled. Shrinking the training set must not also
   change what we score against, or a learning curve would be measuring two
   things at once.
2. Every model in a given cell sees exactly the same rows, in the same order,
   with the same encoding.
3. Every run records how much of its test fold also appeared in training, so
   "the random split leaks" stays a column in the results rather than a claim
   in the write-up.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import sequence_length
from .encoding import one_hot
from .metrics import score_all
from .models import build_model
from .splits import get_split

CELL_KEYS = ["dataset", "model", "split", "fraction", "seed"]


@dataclass(frozen=True)
class RunSpec:
    """One cell of the grid."""

    dataset: str
    model: str
    split: str
    fraction: float
    seed: int


def subsample_train(train_idx: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Shrink the training indices. Deterministic given the seed.

    Only the training side is ever passed here -- see rule 1 above.
    """
    if fraction >= 1.0:
        return train_idx
    rng = np.random.default_rng(seed * 1_000_003 + 17)
    n = min(len(train_idx), max(20, int(round(len(train_idx) * fraction))))
    return np.sort(rng.choice(train_idx, size=n, replace=False))


def run_spec(
    df: pd.DataFrame, encoded: np.ndarray, spec: RunSpec, n_folds: int
) -> list[dict]:
    """Train and score one grid cell across all of its folds."""
    folds = get_split(spec.split)(df, n_folds, spec.seed)
    genes = df["gene"].to_numpy()
    sequences = df["sequence"].to_numpy()
    activity = df["activity"].to_numpy(dtype=np.float64)

    rows: list[dict] = []
    for fold_id, (train_idx, test_idx) in enumerate(folds):
        train_idx = subsample_train(train_idx, spec.fraction, spec.seed + fold_id)
        if len(train_idx) < 20 or len(test_idx) < 10:
            continue

        started = time.perf_counter()
        model = build_model(spec.model, spec.seed)
        model.fit(encoded[train_idx], activity[train_idx])
        predictions = np.asarray(model.predict(encoded[test_idx]), dtype=np.float64)

        train_sequences = set(sequences[train_idx])
        leaked = sum(1 for s in sequences[test_idx] if s in train_sequences)

        rows.append(
            {
                **asdict(spec),
                "fold": fold_id,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "n_test_genes": int(pd.unique(genes[test_idx]).size),
                "test_overlap": leaked / len(test_idx),
                "fit_seconds": round(time.perf_counter() - started, 2),
                **score_all(activity[test_idx], predictions, genes[test_idx]),
            }
        )
    return rows


def build_grid(
    datasets: dict[str, pd.DataFrame],
    models: list[str],
    splits: list[str],
    fractions: list[float],
    seeds: list[int],
) -> list[RunSpec]:
    """The cartesian product, in a stable order."""
    return [
        RunSpec(name, model, split, float(fraction), int(seed))
        for name in datasets
        for model, split, fraction, seed in itertools.product(
            models, splits, fractions, seeds
        )
    ]


def run_grid(
    datasets: dict[str, pd.DataFrame],
    specs: list[RunSpec],
    n_folds: int,
    results_path: Path,
    resume: bool = True,
) -> pd.DataFrame:
    """Run every spec, appending to a tidy CSV as it goes.

    Resumable on purpose: a benchmark you cannot interrupt is a benchmark
    nobody re-runs, and re-running is the point.
    """
    results_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple] = set()
    if resume and results_path.exists():
        previous = pd.read_csv(results_path)
        if len(previous):
            done = set(
                previous[CELL_KEYS].drop_duplicates().itertuples(index=False, name=None)
            )

    encodings = {
        name: one_hot(frame["sequence"], sequence_length(frame))
        for name, frame in datasets.items()
    }

    header_needed = not results_path.exists() or results_path.stat().st_size == 0
    total = len(specs)
    for position, spec in enumerate(specs, start=1):
        key = (spec.dataset, spec.model, spec.split, spec.fraction, spec.seed)
        if key in done:
            continue

        rows = run_spec(datasets[spec.dataset], encodings[spec.dataset], spec, n_folds)
        if not rows:
            continue

        frame = pd.DataFrame(rows)
        frame.to_csv(results_path, mode="a", header=header_needed, index=False)
        header_needed = False

        print(
            f"[{position:3d}/{total}] {spec.model:5s} {spec.split:6s} "
            f"frac={spec.fraction:<5g} seed={spec.seed}  "
            f"rho={frame['spearman_per_gene'].mean():.3f}  "
            f"({frame['fit_seconds'].sum():.0f}s)",
            flush=True,
        )

    return pd.read_csv(results_path)
