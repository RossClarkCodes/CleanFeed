---
name: verify
description: How to actually run CleanFeed on footage, inspect the output, and reproduce benchmarks. Use after any change to the engine, the app or the evaluation harness, before saying it works.
---

# Verify CleanFeed

All commands from the repo root, PowerShell. `$py = ".\.venv\Scripts\python.exe"`.

## 1. Fast checks (must pass)
`& $py scripts/check.py` (lint, unit tests, synthetic acceptance tests; nonzero exit on failure).

## 2. Synthetic evaluation with ground truth
`& $py -m cleanfeed_eval.evaluate --pipeline cleanfeed.pipeline:build_default --scenario mixed --size 640x360 --out out/eval/mixed.json --save-video out/eval/mixed.mp4`
Read the JSON pass/fail table. Then open the side-by-side video and look at it: normal speed, then frame by frame around cuts, fast pans and board battles.
To prove the test can fail, run the same with `--pipeline cleanfeed.api:Passthrough` (coverage must fail).

## 3. Real footage
Dev clips: `data/footage/dev/`, held-out: `data/footage/heldout/` (never tune on held-out).
`& $py -m cleanfeed.cli process data/footage/dev/<clip>.mp4 -o out/<clip>_clean.mp4 --side-by-side out/<clip>_sbs.mp4`
Check: audio present and in sync (`ffprobe` both streams), extract frames with
`ffmpeg -ss <t> -i out/<clip>_sbs.mp4 -frames:v 1 out/frame_<t>.png` and look at boards next to players, sticks over boards, white jerseys, cuts.

## 4. Benchmarks (GPU, never in CI)
`& $py bench/run_bench.py --input <clip> --modes quality,performance` writes `bench/results/<date>_<git-sha>.json` and `.md`. Report p50/p95/max per stage plus decode/encode separately. CPU-only numbers must be labeled CPU-only.

## Reporting
Say which of the above you ran, paste the measured numbers, and name what you did not check.
