"""Unified verification: lint + fast tests (unit + acceptance on synthetic data).

Exit code is nonzero if anything fails. Same command runs locally and in CI.
GPU-marked tests are skipped automatically when no CUDA device is present, and
CI is CPU-only: it does not validate GPU performance.
"""

from __future__ import annotations

import hashlib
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


MANIFEST = ROOT / ".claude" / "protected.sha256"


def check_protected() -> bool:
    """Owner-approved verification files must match the hashes recorded at approval time."""
    if not MANIFEST.exists():
        print("   protected manifest missing")
        return False
    ok = True
    for line in MANIFEST.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, rel = line.split(maxsplit=1)
        path = ROOT / rel
        actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if path.exists() else "missing"
        if actual != digest:
            print(f"   PROTECTED FILE CHANGED: {rel} (approved by the owner; only the owner may change it)")
            ok = False
    return ok


def main() -> int:
    failed: list[str] = []
    t0 = time.perf_counter()
    print("== protected files", flush=True)
    if not check_protected():
        failed.append("protected files")
    else:
        print("   protected files: ok", flush=True)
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
