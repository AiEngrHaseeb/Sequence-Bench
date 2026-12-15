"""Evaluation splits -- wahi variable jiske baare mein poora project hai.

Har strategy ek function hai: (df, n_folds, seed) -> [(train_idx, test_idx), ...]
Ek hi signature rakhne ka faida: runner ko "kaise test karna hai" bhi grid ka
ek axis lagta hai, koi special case nahi.

Seed folds ko kyun hilata hai
-----------------------------
Tidier yeh hota ki folds fix rahein aur seed sirf model ki initialisation
badle. Lekin phir hum ghalat variance naap rahe hote. Asal duniya mein koi
dobara wahi arbitrary fold assignment le kar study nahi dohrata -- woh ek
alag arbitrary assignment leta hai. Isliye seed folds bhi badalta hai, aur jo
spread hum report karte hain woh wahi hai jo doosri team ko sach mein milega.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

Fold = tuple[np.ndarray, np.ndarray]
SplitFn = Callable[[pd.DataFrame, int, int], list[Fold]]


TEST_SIZE = 0.2


def random_split(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> list[Fold]:
    """Aam tareeqa: rows shuffle karo, 80/20 kaat do. Ek hi split.

    Jaan boojh ke simple rakha hai, kyunki yeh control condition hai aur
    standard practice bhi yahi hai -- log aam taur par ek hi random split
    lagate hain. `n_folds` yahan use nahi hota; signature isliye same rakha
    hai taake runner ko dono splits ek jaise lagein.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    cut = int(len(df) * (1 - TEST_SIZE))
    return [(np.sort(order[:cut]), np.sort(order[cut:]))]


RESTARTS = 200


def _pack(names: list[str], counts: dict[str, int], n_folds: int):
    """Greedy bin packing: har gene ko us fold mein daalo jo sabse khaali hai."""
    buckets: list[list[str]] = [[] for _ in range(n_folds)]
    loads = np.zeros(n_folds)
    for name in names:
        target = int(np.argmin(loads))
        buckets[target].append(name)
        loads[target] += counts[name]
    return buckets, loads


def _grouped_folds(groups: pd.Series, n_folds: int, seed: int) -> list[Fold]:
    """Poore groups ko k folds mein pack karo: barabar sizes, aur seed-dependent.

    Do cheezein ek saath chahiye thin:

    1. Folds ke size barabar hon. Ek gene akela ~21% data rakhta hai, to seedha
       assignment folds ko bohot uneven kar deta aur unke scores compare karne
       layak na rehte.
    2. Seed badalne se batwara sach mein badle -- warna "5 seeds" ka gene split
       par koi matlab nahi rehta.

    Sirf largest-first sort se (1) to milta hai lekin (2) nahi: sort shuffle ko
    poora mita deta hai. Sirf shuffle se (2) milta hai lekin (1) nahi.

    Isliye random restarts: seed se kai random orders banao, har ek ko pack karo,
    aur sabse balanced wala rakho. Dono shartein poori.
    """
    counts = groups.value_counts().to_dict()
    names0 = list(counts)
    n_folds = min(n_folds, len(names0))

    rng = np.random.default_rng(seed)
    best_buckets, best_spread = None, np.inf
    for _ in range(RESTARTS):
        order = list(names0)
        rng.shuffle(order)
        buckets, loads = _pack(order, counts, n_folds)
        spread = float(loads.std())
        if spread < best_spread:
            best_buckets, best_spread = buckets, spread

    values = groups.to_numpy()
    folds: list[Fold] = []
    for bucket in best_buckets:
        mask = np.isin(values, bucket)
        folds.append((np.flatnonzero(~mask), np.flatnonzero(mask)))
    return folds


def gene_split(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> list[Fold]:
    """Poore genes hold out karo: model un genes par test hota hai jo usne
    kabhi dekhe hi nahi."""
    return _grouped_folds(df["gene"], n_folds, seed)


def screen_split(df: pd.DataFrame, n_folds: int = 5, seed: int = 0) -> list[Fold]:
    """Poora drug screen hold out karo: bilkul alag experimental setup.

    Gene split se bhi sakht, kyunki hold-out rows mein sirf gene alag nahi --
    activity naapne ka tareeqa bhi alag hai. Bohot chhote screens skip.
    """
    folds: list[Fold] = []
    values = df["screen"].to_numpy()
    for screen in sorted(pd.unique(values)):
        mask = values == screen
        if mask.sum() < 30:
            continue
        folds.append((np.flatnonzero(~mask), np.flatnonzero(mask)))
    return folds


SPLITS: dict[str, SplitFn] = {
    "random": random_split,
    "gene": gene_split,
    "screen": screen_split,
}


def get_split(name: str) -> SplitFn:
    try:
        return SPLITS[name]
    except KeyError:
        raise KeyError(f"unknown split '{name}'. Known: {sorted(SPLITS)}") from None


def overlap_report(df: pd.DataFrame, folds: Iterable[Fold]) -> float:
    """Test rows ka woh hissa jinki exact sequence training mein bhi thi.

    Leakage ka seedha measurement. Isi wajah se "random split leaks" humare
    results table ka ek column hai, write-up ka ek dawa nahi.
    """
    seqs = df["sequence"].to_numpy()
    leaked = total = 0
    for train_idx, test_idx in folds:
        train_set = set(seqs[train_idx])
        leaked += sum(1 for s in seqs[test_idx] if s in train_set)
        total += len(test_idx)
    return leaked / total if total else 0.0