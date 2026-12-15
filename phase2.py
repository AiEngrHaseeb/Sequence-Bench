#!/usr/bin/env python3
"""Phase 2 -- encoding + pehla model + pehla number.

Yahan jaan boojh ke sab seedha likha hai: ek simple 80/20 random split, ek
model, ek score. Koi abstraction nahi. Split module aur baaki models agle
phases mein aayenge, jab unki zarurat banegi.

    python phase2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sequencebench.data import load_dataset, sequence_length  # noqa: E402
from sequencebench.encoding import decode, flatten, one_hot  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "FC_plus_RES_withPredictions.csv"
SEED = 42


def main() -> int:
    # --- 1. Data -------------------------------------------------------
    df = load_dataset(DATA_PATH, dedupe=True)
    length = sequence_length(df)
    print(f"rows {len(df)}, sequence length {length}")

    # --- 2. Encoding ---------------------------------------------------
    X = one_hot(df["sequence"], length)
    y = df["activity"].to_numpy()
    print(f"encoded shape {X.shape}  ->  flat {flatten(X).shape}")

    # Sanity check: encode karke wapas decode karo, wahi sequence milni chahiye.
    original = df["sequence"].iloc[0]
    assert decode(X[0]) == original, "encoding roundtrip fail"
    print(f"roundtrip OK: {original[:20]}...")

    # Har column mein theek ek 1 hona chahiye (har position ka ek hi base).
    assert X.sum(axis=1).max() == 1.0
    print(f"har position par exactly ek base: OK")

    # --- 3. Simple random 80/20 split ----------------------------------
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(df))
    cut = int(len(df) * 0.8)
    train_idx, test_idx = order[:cut], order[cut:]
    print(f"\ntrain {len(train_idx)}  test {len(test_idx)}")

    # --- 4. Model ------------------------------------------------------
    model = RidgeCV(alphas=np.logspace(-2, 4, 25))
    model.fit(flatten(X[train_idx]), y[train_idx])
    predictions = model.predict(flatten(X[test_idx]))
    print(f"chosen alpha {model.alpha_:.3g}")

    # --- 5. Score ------------------------------------------------------
    rho = stats.spearmanr(y[test_idx], predictions).statistic
    print(f"\n*** Spearman rho = {rho:.3f} ***")

    # Reference: ek model jo sirf andaza lagaye (kuch nahi seekha).
    random_guess = rng.random(len(test_idx))
    baseline = stats.spearmanr(y[test_idx], random_guess).statistic
    print(f"random guess ka rho = {baseline:.3f}   (yeh ~0 hona chahiye)")

    # --- 6. Model ne seekha kya? ---------------------------------------
    # 120 weights = 30 positions x 4 bases. Sabse strong kaunse hain?
    weights = model.coef_.reshape(4, length)
    bases = "ACGT"
    strongest = np.dstack(np.unravel_index(
        np.argsort(np.abs(weights).ravel())[::-1][:6], weights.shape
    ))[0]
    print("\nSabse strong 6 rules jo model ne seekhe:")
    for base_i, pos in strongest:
        w = weights[base_i, pos]
        direction = "badhati" if w > 0 else "ghatati"
        print(f"  position {pos:2d} par {bases[base_i]}  ->  activity {direction}  ({w:+.3f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
