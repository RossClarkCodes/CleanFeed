# Dev log

## 2026-12-18
- Environment measured: RTX 3070 Laptop 8 GB (driver 591.86, CUDA 13.1), Ryzen 9 5900HX 8C/16T, **64 GB RAM** (brief said 32), only **~32 GB free on C:**, Python 3.12, FFmpeg 8.1 with NVDEC/NVENC (h264/hevc/av1), no CUDA toolkit, no WSL distro, no Docker, `gh` not logged in. pip OpenCV has no CUDA.
- Native Windows has no Claude Code sandbox. Using repo deny rules + Stop hook + CI + git instead (see README). WSL2 is the alternative but would be a system change.
- Research summary in docs/research.md. Key decision: precision CV first; ML only as a foreground guard; avoid AGPL/GPL/non-commercial models.
- Baseline A (classical) built: yellow kick plate -> board bottom + occlusion cue; board top from a perspective-invariant height ratio (board/kick plate) chosen by a column-consensus edge profile; keep whole board columns where the kick plate is occluded (sampled at full res for thin sticks); board synthesised as a smooth lighting field from visible white board; HSV-histogram cut detection; bypass on low confidence.
- First attempt at board top (per-column strongest edge) latched onto ad lettering and players' heads; the ratio-consensus approach fixed it on the reference still.
- Measured (CPU numpy, 1080p, pan clip synthesised from the reference still): p50 78.8 ms, p95 97.0 ms per frame; end-to-end 8.9 fps with NVDEC/NVENC. 360/360 frames edited; audio stream copied, durations match. Far from the 16.7 ms target: reconstruction (~50 ms) and geometry (~12 ms) are the hot spots.
- Owner approved acceptance.toml. Protected with Edit/Write deny rules (verified: an edit attempt was refused) and a sha256 manifest that check.py verifies (catches shell-level edits that deny rules cannot).
- GPU path (PyTorch 2.11+cu128): upload -> fused-ish band composite -> download. CPU and CUDA outputs agree within 1 level. CPU profile showed render on a whole-band bounding box was the cost; column tiles + float32 cut CPU render 50 -> 24 ms.
- Measured on the 1080p pan clip, processing only (no decode/encode), 120 frames: classical-cuda p50 15.75 ms, p95 17.51, max 18.11. Stage p50: downscale+shot 1.45, geometry 5.48 (CPU), foreground 0.64, board model 2.53, upload 0.67, composite 2.80, download 1.97. Not yet with real broadcast footage.
