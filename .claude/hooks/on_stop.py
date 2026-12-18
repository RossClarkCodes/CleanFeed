"""Stop hook: if Python sources changed since the last commit, run scripts/check.py.

exit 0 -> Claude may stop; exit 2 -> stderr is sent back to Claude to fix.
Retries are bounded: when the hook already fired once for this stop
(stop_hook_active), it lets Claude stop and reports instead of looping.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        payload = {}
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", "*.py", "*.toml", "requirements.lock"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout.strip()
    if not changed:
        print("on_stop: no source changes; skipping check")
        return 0
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=280,
    )
    if proc.returncode == 0:
        print("on_stop: check passed")
        return 0
    tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
    if payload.get("stop_hook_active"):
        print("on_stop: check still failing after one retry; stopping anyway.\n" + tail, file=sys.stderr)
        return 0
    print("scripts/check.py is failing on uncommitted changes. Fix or report it:\n" + tail, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
