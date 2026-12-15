#!/usr/bin/env python3
"""Phase 1 -- data audit.

Dataset agar maujood nahi hai to khud download kar leta hai, phir dono variants
(deduped aur raw) ka audit print karta hai.

    python audit.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from sequencebench.data import audit, load_dataset  # noqa: E402

DATA_URL = (
    "https://raw.githubusercontent.com/MicrosoftResearch/Azimuth/"
    "master/azimuth/data/FC_plus_RES_withPredictions.csv"
)
DATA_PATH = ROOT / "data" / "raw" / "FC_plus_RES_withPredictions.csv"


def ensure_data() -> Path:
    if DATA_PATH.exists():
        print(f"dataset mil gaya: {DATA_PATH}")
        return DATA_PATH
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading -> {DATA_PATH}")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print("download done")
    return DATA_PATH


def main() -> int:
    path = ensure_data()

    for name, dedupe in [("deduped", True), ("raw", False)]:
        df = load_dataset(path, dedupe=dedupe)
        print(f"\n=== [{name}] ===")
        print(audit(df).summary())

    # Duplicate ka ek real example, taake dikhe ho kya raha hai.
    raw = load_dataset(path, dedupe=False)
    dupes = raw[raw.duplicated("sequence", keep=False)].sort_values("sequence")
    if len(dupes):
        first = dupes["sequence"].iloc[0]
        print("\n=== Duplicate ka example (raw mein) ===")
        print(
            dupes[dupes["sequence"] == first][
                ["sequence", "gene", "screen", "activity"]
            ].to_string(index=False)
        )

        deduped = load_dataset(path, dedupe=True)
        print("\nDedupe ke baad wahi sequence:")
        print(
            deduped[deduped["sequence"] == first][
                ["sequence", "gene", "activity", "n_measurements"]
            ].to_string(index=False)
        )

    print("\nPhase 1 OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
