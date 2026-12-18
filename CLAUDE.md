# CleanFeed

Local, real-time removal of dasher-board advertising from hockey broadcasts: ads become a natural white board; players, sticks, puck, officials, netting and glass stay untouched. Precision CV + compositing, not generative video.

## Commands
- Setup (CPU-only, what CI uses): `py -3.12 -m venv .venv; .\.venv\Scripts\python.exe -m pip install uv; .\.venv\Scripts\python.exe -m uv pip sync requirements.lock; .\.venv\Scripts\python.exe -m uv pip install --no-deps -e .`
- Setup (GPU, this laptop): same but `uv pip sync requirements-gpu.lock --index-strategy unsafe-best-match` (PyTorch 2.11 + CUDA 12.8).
- Verify (what CI runs, must exit 0 before any commit): `.\.venv\Scripts\python.exe scripts/check.py`
- GPU benchmark (never part of CI): `.\.venv\Scripts\python.exe bench/run_bench.py`
- Add a dependency: edit `pyproject.toml`, re-run the `uv pip compile` command recorded at the top of each lock file.

## Rules (and why)
- Altering a gameplay pixel is worse than leaving an ad visible. When confidence is low, pass the original frame through unchanged.
- `tests/acceptance/` and `acceptance.toml` hold the owner-approved quality bar. Do not edit them to make code pass; if a threshold looks wrong, say so and ask. (Enforced by deny rules once approved.)
- Report only measured numbers. Label CPU-only results as such; CI never validates GPU performance.
- Footage under `data/footage/` may be broadcast material: never commit, upload or publish it. Separate dev clips from `data/footage/heldout/`; never tune on held-out clips.
- Stay inside this repo. No system-wide installs, driver changes, or edits to other Python/AI installs. Ask before pushing, publishing, merging, or anything that leaves the machine.
- Log major decisions and experiment results in `docs/DEVLOG.md` (short, dated).

## Done means
`scripts/check.py` passes, the verify skill (`.claude/skills/verify/SKILL.md`) was followed on real output, and the processed video was actually looked at.
