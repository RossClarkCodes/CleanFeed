"""Unified verification: lint + fast tests (unit + acceptance on synthetic data).

Exit code is nonzero if anything fails. Same command runs locally and in CI.
GPU-marked tests are skipped automatically when no CUDA device is present, and
CI is CPU-only: it does not validate GPU performance.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STEPS: list[tuple[str, list[str]]] = [
    ("ruff lint", [PY, "-m", "ruff", "check", "src", "tests", "scripts", "bench"]),
    ("unit tests", [PY, "-m", "pytest", "tests/unit", "-m", "not gpu"]),
    ("acceptance tests", [PY, "-m", "pytest", "tests/acceptance", "-m", "not gpu"]),
]


def main() -> int:
    failed: list[str] = []
    t0 = time.perf_counter()
    for name, cmd in STEPS:
        print(f"== {name}: {' '.join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))}", flush=True)
        t = time.perf_counter()
        rc = subprocess.call(cmd, cwd=ROOT)
        status = "ok" if rc == 0 else f"FAILED (exit {rc})"
        print(f"   {name}: {status} in {time.perf_counter() - t:.1f}s", flush=True)
        if rc != 0:
            failed.append(name)
    print(f"== total {time.perf_counter() - t0:.1f}s")
    if failed:
        print("CHECK FAILED: " + ", ".join(failed))
        return 1
    print("CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
