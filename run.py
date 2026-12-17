#!/usr/bin/env python3
"""SequenceBench -- run the whole benchmark with one command.

    python run.py              # tests, then every phase in order
    python run.py --fast       # skip phase 5 and 8 (the long grid runs)
    python run.py --no-tests   # skip the test suite
    python run.py --fresh      # discard results/ first and recompute

Reproducibility is the point of this file. One command, fixed seeds, results
written as they are produced. The long grid resumes if interrupted, so stopping
this halfway and starting again costs nothing.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

PHASES = [
    ("audit.py", "data audit", True),
    ("phase2.py", "encoding and first model", True),
    ("phase3.py", "random split vs gene split", True),
    ("phase4.py", "three models", True),
    ("phase5.py", "the grid and learning curves", False),
    ("phase6.py", "reference and calibration", True),
    ("phase7.py", "figures", True),
    ("phase8.py", "dataset overlap", False),
]


def run(command: list[str], label: str) -> bool:
    print(f"\n{'=' * 78}\n  {label}\n{'=' * 78}", flush=True)
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT)
    elapsed = time.perf_counter() - started
    status = "ok" if result.returncode == 0 else f"FAILED ({result.returncode})"
    print(f"\n  -> {label}: {status} in {elapsed:.0f}s", flush=True)
    return result.returncode == 0


def main() -> int:
    fast = "--fast" in sys.argv
    fresh = "--fresh" in sys.argv
    skip_tests = "--no-tests" in sys.argv

    if fresh and RESULTS.exists():
        for path in sorted(RESULTS.rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        RESULTS.rmdir()
        print(f"removed {RESULTS}")

    failed: list[str] = []

    if not skip_tests:
        if not run([sys.executable, "-m", "pytest", "tests", "-q"], "test suite"):
            print("\nTests failed. Fix them before trusting any numbers below.")
            return 1

    for script, label, quick in PHASES:
        if fast and not quick:
            print(f"\n  -- skipping {script} ({label}) under --fast")
            continue
        if not run([sys.executable, script], f"{script} -- {label}"):
            failed.append(script)

    print(f"\n{'=' * 78}")
    if failed:
        print(f"  FAILED: {', '.join(failed)}")
        return 1
    print("  All phases completed.")
    print(f"  Results : {RESULTS / 'runs.csv'}")
    print(f"  Figures : {RESULTS / 'figures'}")
    print(f"  Reports : {ROOT / 'REPORT.md'}, {ROOT / 'REPORT_SHORT.md'}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
