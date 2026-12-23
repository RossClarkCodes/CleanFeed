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
- Bench harness (bench/run_bench.py) showed the real bottleneck: with FFmpeg pipes, end-to-end was 39.8 fps / 83 ms latency although processing was ~16 ms. FFmpeg pipe decode alone tops out at ~100 fps (CPU swscale to BGR + 6 MB/frame through a pipe).
- PyNvVideoCodec 3.0.0 (MIT) probe: NVDEC->torch 673 fps, torch->NVENC 441 fps. Engine refactored around frame accessors (frames.py) so analysis needs only a downscaled copy + a few samples; full frame stays on GPU (process_gpu). GpuVideoWriter muxes NVENC H.264 with the source audio (stream copy).
- Bug found and fixed: `-shortest` with a raw H.264 input (no timestamps) silently dropped the audio. Now +genpts and an explicit -t.
- Measured GPU-resident end-to-end (1080p60 pan clip, 360 frames): 66.2 fps, decoded->encoded latency p50 14.2 / p95 16.9 ms, processing p50 13.8 / p95 16.4 ms, 16/360 frames over 16.67 ms, one 150 ms first-frame warm-up outlier, VRAM peak 485 MB (nvidia-smi). CLI with side-by-side export: 54 fps. The app subagent was using the GPU concurrently during some runs; numbers will be re-measured on an idle GPU.
- Ad plate (plate.py, plate_gpu.py): difference keying in rectified board coordinates. Virtual ads are a rigid texture that only translates with the camera, so a running per-pixel model of the board strip keys anything that does not match it (sticks, gloves, parts of players that do not cross the kick plate). It learns only from agreeing pixels; uses a tighter threshold over plain white board (white jerseys); after 45 frames of persistent disagreement it adopts the new content (animated ads); if >50% disagrees at once it relearns, and the original is shown while it does. With a warm plate, kick-plate keep-columns shrink from a 35% to an 8% margin. Lock-on: the first 1-2 frames of each shot pass through unchanged.
- First version left ad outlines visible during a pan (registration error of 1-2 px from the 160 px thumbnail phase correlation). Fixed with a sub-pixel phase-correlation refinement on the strip itself plus a residual that is tolerant of misalignment (distance outside the 3x5 min/max range of the plate). After the fix, viewed frames of the pan clip show no outlines.
- New rule in both compositors: pixels already within ~4 levels of the synthesised board are left untouched (smoothstep 4..12). This reduces needless changes and protects white objects over white board.
- Cost (measured with two other GPU processes running): process_gpu stage p50 is shot 2.3, geometry 6.2, foreground+plate 5.9, board model 2.4, composite 2.8, **total 20.4 ms p50 / 24.2 p95**, which is over the 16.67 ms budget. A numpy plate took 15 ms; the GPU port brought it to about 3 ms. The next step is to overlap analysis and compositing, and to re-measure on an idle GPU.
- PyNvVideoCodec added to the `gpu` extra and requirements-gpu.lock (was installed by hand).
- Pipelined stream (`process_gpu_stream`): shot+geometry of frame N+1 runs in a worker thread while frame N is keyed and composited. 300 frames of the pan clip: 69-71 fps vs 45-57 fps serial, bit-identical output, one extra frame of latency.
- Verification suite landed (synthetic generator, metrics, 11 scenarios, test pipelines incl. oracles and 8 deliberately broken ones). Its first run against the engine exposed real defects, fixed and re-measured on the synthetic set:
  - A stick present from the first frame of a shot was learned into the plate and painted over (126/174 px at 1280x720). Fixes: cap-rail occlusion (spatial test: something crosses the board TOP edge, continuous across it); per-pixel "clean" flag (a plate pixel counts as ad only if it was learned while its column was unoccluded); plate trust after 4 agreeing frames instead of 2. Result on `static` 1280x720: no object altered >2% in any frame (was 51% at frames 1-2).
  - Goal net altered ~10% in most frames (kick plate visible through the mesh, so not flagged). Fix: fill gaps < 2 band heights between occluded runs. Result on `board_battle`: no net damage.
  - Keep-columns replaced by the plate key inside occluded columns (strict threshold, no misalignment tolerance, never-clean pixels kept). The wide column blocks remain only while the plate is cold.
- Acceptance suite now (640x360, synthetic): pooled foreground altered passes in 4/5 scenarios; per-object fails (stationary-at-shot-start sticks, faint motion-blur pixels over white board); coverage 6-61%, PSNR 8-14 dB, lock-on never reached. Board PSNR is dominated by leftover ad pixels: repainted pixels alone score 28.9 dB on `static`. Low coverage in fast_pan / thin_objects / white_jerseys is not yet diagnosed.
- check.py fails on these acceptance results, so nothing is committed since the GPU-resident commit. The commit gate needs an owner decision (see summary to owner).
- Desktop app (app subagent) runs: playback with A/V sync (waveOut sample clock), processed/original/side-by-side, export with audio, diagnostics overlay. Measured 37-39 fps display on the pan clip with serial process_gpu (~25 ms/frame at that time); it does not yet use process_gpu_stream.

## 2026-12-21 | Far-board cleanup experiment on 3cd3a65

- Fixed geometry when yellow ads touch the kick plate. Check for ice below, reject large gaps and refine the cap rail against the image. Restore local shading instead of leaving outlines between the new surface and the original ink.
- Default to a small foreground segmentation network in board coordinates, with motion, line and equipment guards. Clear state on cuts. Protect a larger entering margin during fast pans. Tall black lettering on light panels no longer triggers the extra faint-puck guard when the network also identifies background. The original plate path remains available through ClassicalPipeline.
- Trained locally from scratch for 7,600 steps with batches of 24. Weakly keyed examples from eight training games yielded 995 background and 513 player candidates. Augmentation included sticks, pucks and synthetic sequences with seeds 724–733, 835–853 and 960–987. OpenCV ONNX and CUDA NPZ use the same folded weights. No held-out games were used. The three preview games were excluded from training but used for iterative inspection, so these are development results.
- Pipelined GPU file export with one frame of lookahead. Set packet timestamps to the input rational rate to avoid rounding 59.94 fps to 60. The desktop app and CLI share the new default mask.

### Evaluation

The existing 480 × 270 acceptance generator, seed 0, was run with the default pipeline on this CUDA laptop. The input frames and geometric analysis use CPU arrays. These quality tests do not measure GPU throughput. Thresholds and acceptance tests are unchanged.

| Scenario | Previous ad coverage | Updated ad coverage |
| --- | ---: | ---: |
| Mixed | 41.34% | 81.36% |
| Board battle | 61.07% | 83.89% |
| Fast pan | 25.85% | 69.08% |
| Thin objects | 6.02% | 65.69% |
| White jerseys | 13.04% | 67.88% |

The 60-frame thin-object scenario had zero altered foreground pixels under the harness metric. Mixed had one altered player pixel on frame 222. Board battle still changed 9 of 712 pixels on a net in its worst frame. Mean mixed flicker improved from 22.11 to 11.71 while the thin-object case got worse, from 14.52 to 15.64. The 97% coverage goal, fidelity, flicker and lock-on requirements remain open.

- Protected files and Ruff passed. 92 non-GPU unit tests and 4 GPU unit tests passed. The acceptance run had 24 passes, 25 failures, one skip and one deselection. All five scenarios missed the coverage, fidelity, mean and p99 flicker, and lock-on thresholds. The overall check fails. No commit or push.
- A separate 600-frame mixed run at 640 × 360 reached 74.85% coverage. It altered 25 of 27 puck pixels on frame 383. The thin-object aggregate hides this failure. The earlier 300-frame 640 × 360 passthrough control scored 3.48% coverage. Inspect the puck during pans before extending deployment. These are synthetic metrics. No real-game annotations or whole-game quality claims.
- The Jets–Blues sample starts at 3:49. For the unobstructed 900 × 32 faceoff patch starting at (150, 122), the first 240 frames contain 4,535,058 originally dark or coloured pixel samples. Of these, 710,704 remained in the previous output and 25,886 in the new output. This is a local ink proxy only. See experiments/board_residue.py. Checked rendered frames including a Ducks–Canucks goal and Blues–Bruins celebration. Expect small dots and fragments near sticks, blue edges around officials and intermittent ad visibility on pans. The three audio/video files passed full decode and duration checks at 60000/1001 fps.
- RTX 3070 Laptop GPU, NVDEC/NVENC, 720p. With concurrent tests, the pipelined CLI processed 1,200 Jets–Blues frames at 35.75 fps and 720 frames from the second reel at 43.19 fps. No verified live 60 fps. The separate serial resident benchmark reached 31.7 fps on the first 120 frames. Decode and encode in isolation measured 195.9 and 247.6 fps respectively. The short benchmark closed the longer source pipes at the frame limit, producing FFmpeg pipe warnings. The delivered videos used full inputs. The benchmark files dated 20261221-095521 record the measured stage timings on the modified working tree. Their Git ID identifies the base revision.
- Local setup uses the existing GPU environment for its dependencies through the project venv. A standalone installation should use the lockfile steps in README.md.

## 2026-12-21 | Corner stability and glass panels

- Follow the rail and yellow kickplate separately around the bend. Remove coloured fringes while retaining neutral glass posts. Register small sections of the boards across frames to limit brief flashes of ink and abrupt fill brightness changes. Guard moving pucks and white stick tape. Export can check the next frame for a new shot. Live preview still passes the first frame through.
- Track bright printed panels above the boards, confirm over three frames, then blend in a soft patch from nearby glass. This approximates the crowd behind signs. Dark or partial signs can survive. Protect the score graphic. Player labels, stick edges and small letter fragments remain difficult, particularly in the last six seconds of CleanFeed-Corner-Plays.mp4.
- Compared with the preceding local build, experiments/corner_flicker.py counted the following one-frame luma excursions in motion-aligned curved board regions. Exclude samples already changing substantially in the source. Counts measure pixels, not whole frames, glass quality or viewer comfort.

| Play | Measurable frames | Previous | Updated |
| --- | ---: | ---: | ---: |
| Jets at Blues, closing corner | 438 | 1,895 | 587 |
| Ducks and Bruins clips | 558 | 5,774 | 2,830 |
| Kraken at Columbus, left | 358 | 6,148 | 4,352 |
| Kraken at Columbus, right | 358 | 2,329 | 1,638 |
| Kraken at Columbus, overtime | 358 | 5,592 | 3,853 |

- Protected files, Ruff and all 124 unit tests passed, including four GPU tests. Acceptance had 24 passes, 25 failures, one skip and one deselection. All five synthetic scenarios still missed coverage, board fidelity, mean and p99 flicker, and lock-on targets. Overall check failed. No commit or push.
- In the longer 600-frame mixed synthetic run at 640 x 360, no puck pixels changed, but some stick and official pixels did. Mean flicker went from 14.64 to 14.95. This run preceded the last printed-panel check. Replaying all five source sequences with that check showed no change to panel tracks.
- The three new 720p exports with stereo audio passed full decode and timing checks at 60000/1001 fps. Offline throughput under concurrent load was about 15 to 25 fps. Real-time 60 fps remains unverified.

## 2026-12-21 | Ice sponsor preview and stable game assignments

- Added scripts/intake.py to preserve reviewed assignments and detect exact duplicate MP4s. Scanned 17 distinct files (11 training, 3 validation, 3 test). Nothing was retrained. Use the manifest for future training. The previous external trainer would sort the entire pool again.
- Reduced the BoardHistory CPU median from 1.774 to 1.011 ms and p95 from 2.380 to 1.411 ms on 101 cached dev strips, five rounds on one CPU thread. Masks matched the earlier implementation. This only measures that stage.
- Added optional --ice-profile support to the CPU and CUDA file pipelines. Calibrate clear printed sponsors from isolated samples using scripts/ice_profile.py. Match below the kickplate, use local optical flow and a robust affine fit, ease new mid-shot matches in, and preserve small dark objects at full resolution. Tracking uses no future picture. File export can still use one frame of lookahead for board acquisition.
- The four St. Louis samples came from the same development clip (frame, x, y, w, h). Local profile out/ice/stl-ice.npz used (238,228,211,250,66), (238,786,211,186,66), (500,587,342,211,132), (782,461,298,174,124). The test is specific to this camera. No generalisation claim. In two fixed regions (x 252..473 and 790..970, y 212..274) over the first 240 frames the number of luma samples below 175 fell from 841,146 to 984 against the boards-and-glass export. This is a local residue check only. A few dark fragments remain during spotlights. Partial marks reappear at the frame edges. Faint sticks and skate tips can soften. Other on-ice ads, including the near side and the arena name around the crest, are untreated.
- Final 1,200-frame 720p GPU export processed at 19.67 fps (61.01 seconds, CUDA stream with NVDEC and NVENC, 47.26 ms processing p50 and 59.86 ms p95 excluding the front stage). This includes some concurrent test activity. Real-time 59.94 fps remains out of reach. Full 20.020 s preview and 15.515 s comparison passed FFmpeg decode with matching audio timing. Inspected the faceoff, spotlight, both blue lines, and a player crossing the lettering.
- Ruff and protected files passed. 130 CPU and 5 GPU unit cases passed in the main runs. The updated ice and intake cases passed separately including one additional CPU case for fading and puck protection. Standard synthetic board acceptance still has 25 failures, 24 passes, one skip and one deselection. The optional ice pass is off by default, so those acceptance tests do not measure its performance. No commit or push.

## 2026-12-21 | Eleven new games, board training and rail recovery

- Found 11 distinct new 1080p highlights totalling 57 min 13 s. Kept earlier game assignments, leaving 22 training, 3 validation and 3 test recordings. Used only the new training games for this fit and review. No footage or logo crops in source control.
- Sampled 264 frames and reviewed 104 board strips. Trained the small board classifier on 83 frames with 62,545 exposed columns and 3,769 foreground columns. Reserved every fourth reviewed picture per game. On those 21 diagnostic frames, filtering the previous cached foreground masks reduced retained dark samples in labelled exposed ranges from 4,421 to 2,708 with zero mask changes in the 774 labelled foreground columns. This is a local mask diagnostic. It cannot measure full-game quality or generalisation to other arenas. See scripts/prepare_ink.py, experiments/ink_labels.json and scripts/train_ink.py.
- Re-fit the rail from the current frame when the kickplate stays stable but the apparent board height collapses. Require confirmation from the top edge in that same picture. This recovered 11 frames in the Boston zoom where the fit briefly followed the lettering. Protect clocks with a lower border and reject simultaneous flashes of matching coloured ink in the motion cue. Dark, ambiguous or occluded material retains extra protection.
- Track dark and split glass ads. Smooth exits and avoid painting duplicate ice targets. Registered 19 local references across these 11 recordings. Automatic lookup requires the same recording path, size and timestamp, plus the original profile stamp. The desktop preview, desktop export and CLI use these bindings. The 720p test excerpts were recoded separately, so their profiles were supplied explicitly. The 1080p Winnipeg CLI test used automatic lookup. Crops cover specific sponsors and camera angles. A moving mask can still leave edges, cover stick tips, expose text or soften glass. The ice by the Winnipeg net was left alone where the glove and goal line made calibration unreliable.

The following counts compare the previous working build to this build at 720p and 60000/1001 fps. Use experiments/corner_flicker.py with --all-boards, or omit the flag for curves. Count one-frame brightness excursions after motion alignment. The source must be locally stable. The previous build had no profiles for these recordings. Ice and glass are outside this measurement. Full test excerpts include sections omitted from the reels.

| Play | Frames measured across boards | Previous | Updated | Previous curves | Updated curves |
| --- | ---: | ---: | ---: | ---: | ---: |
| Philadelphia / Boston | 337 | 12,669 | 1,114 | 7,221 | 1,058 |
| Dallas / Winnipeg | 898 | 9,993 | 6,602 | 5,448 | 4,115 |
| Montreal / Minnesota | 309 | 361 | 354 | 70 | 58 |
| Ottawa / Chicago | 394 | 1,824 | 2,216 | 715 | 578 |
| Total | 1,938 | 24,847 | 10,286 | 13,454 | 5,809 |

- **Superseded.** The later frame-order audit found stale frames in the encoder output. Do not rely on these percentages. The pooled count fell 58.6% over 29,242,457 measured board samples and 56.8% on curves. Boston accounts for most of the gain. In Ottawa, the fast pan past the tire graphic still reveals black fragments and the full-board count rose 21.5%. Re-encoding, alignment and player motion can affect the counts. This does not establish comfort or a reduction in all visible flicker.
- Protected files and lint passed. All 164 CPU and 5 GPU unit cases passed. The standard check still failed with 25 synthetic acceptance failures, 24 passes, 1 skip and 1 deselection. All five scenarios missed coverage, board fidelity, mean and p99 flicker and lock-on. The separate 600-frame 640 x 360 mixed run cleaned 75.32%, versus 3.27% for passthrough. Mean flicker was 14.88 versus 21.01. No puck pixels changed in the synthetic run. Some players, officials and sticks were affected. In the worst instance, 24 of 191 stick pixels changed. No claim of universal puck protection.
- All three exports passed full H.264/AAC decode at 60000/1001 fps. Dallas-Winnipeg has 900 frames at 1080p. Around-the-League has 1,543 frames across six plays at 720p. Training-Comparison has 1,197 frames at 720p with the previous output above the new one. Audio start times matched and track durations differed by at most 5 ms. Inspected sample frames and individual transitions around failures. No commit or push.
- RTX 3070 Laptop. Rendering 900 frames of the original Winnipeg file with automatic ice tracking at 1080p reached 15.72 fps during concurrent work. Repeating it with the other renders stopped reached 23.17 fps over 38.84 s. Processing excluding the parallel front stage measured 38.34 / 72.61 / 414.26 ms (median, p95, maximum). The separate serial GPU resident benchmark on 234 frames of Columbus at 720p without an ice profile reached 26.6 fps, with processing 31.801 / 63.768 / 404.401 ms. Decode and encode alone reached 257.8 and 376.7 fps. All 234 frames missed 16.67 ms. See bench/results/20261221-112926_3cd3a65.json. The Git ID identifies the base revision. This remains offline processing.

The table below records stage timings for the 720p Dallas-Winnipeg comparison input with ice enabled under concurrent load. Shot and geometry run in parallel with the back end. The total excludes them.

| Stage | Median ms | p95 ms | Maximum ms |
| --- | ---: | ---: | ---: |
| Board model | 3.41 | 4.45 | 7.80 |
| Composite | 4.47 | 7.47 | 20.17 |
| Foreground | 25.76 | 34.79 | 263.58 |
| Geometry | 13.25 | 16.25 | 27.71 |
| Glass | 0.01 | 4.75 | 10.44 |
| Ice composite | 2.37 | 4.07 | 29.18 |
| Ice track | 3.22 | 7.52 | 318.21 |
| Shot | 4.75 | 9.05 | 314.66 |
| Total | 39.95 | 56.85 | 349.81 |

## 2026-12-21 | Frame order, board stability and unfamiliar rinks

- The earlier 58.6% estimate is superseded. The encoder was reading a shared surface before its CUDA copy completed. Even a correct frame count and timestamp check missed this. On the previous 900-frame Winnipeg export 196 bottom-of-frame samples were closer to the preceding source picture. The corrected encoder waits on the producer stream. A 192-frame barcode test checks image content across scanlines. All 1,283 frames in the new 1080p Winnipeg goal excerpt matched their own source position in a five-frame neighbourhood.
- After a missed rail, require sustained detections before cleaning again. Search near the last rail only with evidence in the current picture. Check for a yellow crest or overlapping printed panel. Keep continuous dark full-board graphics when the key is unreliable. The latter preserves the Winnipeg goal animation and can also leave a full-colour sponsor intact. Use original adjacent frames for local ink checks. Protect occluded columns, faint streaks and blurred stick tape.
- Broadened glass detection to cover dark and low horizontal panels. Minnesota went from 0 to 309 frames with glass cleanup out of 311. Boston at New Jersey went from 9 to 129 out of 131. A glass patch uses a soft estimate of the background. Panel counts only measure activity. Unusual signs, near-side ice behind glass, end-zone prints, and fragments immediately around players can remain.
- Registered profiles take priority. The optional discovery mode learns up to six isolated prints in memory. It starts off for each new recording. No model was retrained during this follow-up.

### Rerendered previous build versus update

Both builds used the fixed encoder, the same 720p 59.94 fps clips and the same registered ice profiles. Only the update enabled experimental discovery for the unregistered clips. The geometry and shot tracker for scoring were frozen from the earlier build. The local command in `experiments/corner_flicker.py` counts a brief luma reversal over 30 levels relative to the local ranges of both neighbours. It excludes similar reversals in the source. These are pixel samples, not flashes seen by a person. Camera motion, compression and foreground movement still affect them. Lower counts may reflect passing through more frames.

| Development excerpt | All boards before → after | Curves before → after |
| --- | ---: | ---: |
| Ottawa / Chicago | 1,661 → 1,678 | 582 → 430 |
| Dallas / Winnipeg | 5,042 → 3,166 | 3,253 → 1,716 |
| Philadelphia / Boston, corner | 1,138 → 983 | 1,095 → 944 |
| Montreal / Minnesota | 354 → 377 | 58 → 52 |
| Philadelphia / Boston, bench | 583 → 647 | 225 → 264 |
| Boston / New Jersey | 1,512 → 1,036 | 712 → 573 |
| Total | 10,290 → 7,887 | 5,925 → 3,979 |

The six development excerpts had 37,083,684 eligible samples and 12,790,743 on curves. Reversals fell 23.35% overall and 32.84% on curves. Both builds edited 2,533 of 2,553 frames. Three clips got worse in the full-board measure. Excessive removal of the tire graphic produced distracting holes, so the filter leaves some of the graphic visible near a player.

### Unregistered recordings

The three eight-second validation excerpts came from games excluded from classifier training. These are development diagnostics, not a blind final test. The held-out test games remain separate.

| Excerpt | Full board counts | Curve counts | Cleanup switches | Edited frames |
| --- | ---: | ---: | ---: | ---: |
| Los Angeles / Pittsburgh | 30,107 → 1,529 | 3,219 → 544 | 33 → 1 | 409 → 354 |
| Carolina / Utah | 5,371 → 5,292 | 767 → 786 | 3 → 3 | 447 → 445 |
| Dallas / Edmonton | 55,876 → 5,622 | 7,673 → 1,834 | 3 → 1 | 465 → 337 |

Across 1,439 frames the update switched 5 times versus 39. It left 185 more frames unedited, about 3.09 s. Much of the reduction came from leaving team graphics intact and delaying reacquisition. There were 12,443 versus 91,354 one-frame excursions over 19,558,327 board samples. The unfamiliar-ice experiment picked up the NHL Shop logo on 174 frames of Pittsburgh and did not engage in the other two excerpts. Unrecognized sponsors remain visible.

### Performance

On the RTX 3070 Laptop the 1,283-frame Winnipeg export ran at 26.96 fps in the pipelined NVDEC and NVENC loop, with processing p50 / p95 / maximum of 36.51 / 68.97 / 462.15 ms excluding the overlapping front stage. The clip includes the goal graphic and celebration. 996 frames were edited. The output was 21.405 s at 59.94 fps. This is offline processing.

The separate 234-frame Columbus benchmark measured 27.4 fps at 720p without an ice profile. All 234 frames exceeded 16.67 ms. Processing was 29.99 / 66.976 / 434.509 ms. Decode alone reached 255.3 fps and encode alone 360.7 fps. See `bench/results/20261221-120531_3cd3a65.json`. The benchmark predates the last two geometry checks and the Git ID identifies the base revision.

The table below shows milliseconds on the 900-frame 720p Winnipeg excerpt during other work. The foreground pass remains the largest sustained cost.

| Stage | p50 | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Shot | 3.08 | 8.30 | 300.76 |
| Geometry | 12.00 | 14.88 | 18.31 |
| Foreground | 21.17 | 28.57 | 237.56 |
| Board model | 2.88 | 3.86 | 6.06 |
| Composite | 0.99 | 1.60 | 2.60 |
| Glass | 0.01 | 7.53 | 10.91 |
| Ice tracking | 3.09 | 7.67 | 299.73 |
| Ice composite | 2.32 | 4.43 | 5.44 |
| Total excluding overlapping front stage | 31.71 | 41.24 | 329.28 |

### Verification

- Protected manifest and Ruff passed. 195 CPU unit tests and 12 GPU unit tests passed. Run GPU tests with `python -m pytest -s tests/unit -m gpu` on Windows. In an earlier run pytest file-descriptor capture interfered with the optional CUDA compiler and two tests skipped. The regular tensor path remains available.
- `scripts/check.py` still fails the unchanged synthetic quality suite. 24 checks passed, 25 failed, one skipped and one deselected. The failures concern coverage, board fidelity, mean and p99 flicker and time to lock in each of five scenarios.
- On the separate 600-frame mixed run, coverage was 76.43% against a 97% goal. The unfiltered control scored 3.27%. Mean flicker was 14.71 against a limit of 1.0. Thin-object retention rounded to 100% but one small player lost one of 35 pixels, exceeding the 2% per-object limit. Pixels changed outside the intended area fell to 0.0358%. No stale geometry frames were reported. Review footage still shows print fragments near foreground objects.
- All four private exports decoded completely with stereo AAC and 60000/1001 fps H.264. Stream durations differed by under 2 ms. Reviewed samples of the cuts, puck and players, moving camera, goal graphic, glass and curved panels. The final yellow-panel recheck was inactive throughout Winnipeg and all six development excerpts. Its only activation among the three unregistered clips was Pittsburgh, which was rendered and scored again. Real footage lacks pixel-level ground truth. These checks do not establish live playback or complete removal.

## 2026-12-21 | Board stability and player crossings

- Check the colour and shape of previously visible print in local, motion-aligned sections of board. Recheck a displaced rail under warm ads and reject thick red graphics as rails. File exports use neighbouring masks and longer history, with no averaging of the game pictures. Added a CUDA strip sampler and a faster lighting estimate.
- Extended the local ice profiles for Winnipeg, Boston, Chicago and Toronto. Improved glass texture and recognition of dim blue panels. The Boston glass tracker was active on 454 of 456 frames, up from 295. This measures activity only. Nearby spectators can repeat and sponsors can still show at the edge.
- Rejected broad colour suppression after it changed a stick. Protected weak white helmets above an occluded uniform. In the Boston crossing on frames 311–359, average absolute luma error on the bright crown fell from 26.25 to 1.80 in the rendered excerpt and measured 2.42 in the re-encoded game reel. The area directly below it went from 24.55 to 4.19 in the reel. This is one development play.

### Review of 720p exports

Counted individual board samples more than 30 luma levels beyond both adjacent local ranges, excluding the same changes in the source. Used the same camera estimates from the earlier detector for both versions. The proxy in `experiments/corner_flicker.py` is sensitive to compression, moving players and alignment. It measures neither the number of visible flashes nor viewer comfort.

| Excerpts | Earlier | Updated | Earlier on curves | Updated on curves |
|---|---:|---:|---:|---:|
| Six from previous review | 8,263 | 3,854 | 4,015 | 1,821 |
| Seven more with the previous pipeline as control | 49,247 | 24,401 | 30,192 | 14,486 |
| Three separate games without registered profiles | 12,465 | 11,157 | 3,183 | 3,001 |

The 13 development clips cover 4,603 measurable frames. The three independent clips cover 1,311. Pittsburgh got worse, from 1,551 to 1,651 overall and from 563 to 803 in the corners. The Winnipeg photo behind the net remained the largest source of residual flashes in the stress reel. Rejected two later matching experiments on that clip. Pixel excursions rose from 16,115 to 21,590 with patch matching and 23,609 with panel-wide confirmation. Some rink lettering remains visible under occlusion or during camera changes.

### Verification

- Protected manifest, Ruff, 237 CPU unit tests and 15 CUDA tests passed. The unchanged acceptance suite failed 25 checks on coverage, fidelity, average and p99 flicker, and acquisition time across five scenarios. 24 passed, one skipped and one deselected.
- In the separate 600-frame mixed run, coverage was 76.60% versus a 97% goal and 3.27% for the passthrough control. Average flicker was 14.60 against 1.0. Thin-object retention rounded to 100%. One 35-pixel player lost one pixel, above the 2% per-object limit. No stale geometry or edits to non-rink frames were reported.
- The four private videos passed complete audio and video decode, frame count and stream timing checks at 60000/1001 fps with stereo AAC. Reviewed the centre crest, goal, player crossing, pan, glass and difficult corner samples. No real footage has pixel ground truth.
- On the 234-frame Columbus 720p clip without ice tracking, the GPU-resident path reached 32.3 fps on an RTX 3070 Laptop. Processing p50/p95/max was 26.548/51.063/390.013 ms. Every frame missed 16.67 ms. Decode alone reached 277.0 fps and encode 372.6 fps. The 1080p file export with ice tracking ran at 14.94 fps during other jobs. See `bench/results/20261221-180351_3cd3a65.json` for the benchmark and stage breakdown.

| CUDA with host frames, ms | p50 | p95 | Max |
|---|---:|---:|---:|
| Shot | 1.084 | 1.429 | 1.746 |
| Geometry | 6.247 | 7.594 | 9.448 |
| Glass | 0.330 | 3.265 | 4.265 |
| Foreground | 18.032 | 20.231 | 23.334 |
| Board lighting | 1.411 | 1.653 | 1.959 |
| Upload | 0.412 | 0.514 | 0.689 |
| Composite | 0.471 | 0.657 | 0.901 |
| Download | 5.041 | 5.376 | 5.862 |

## 2026-12-21 | Recorded playback and export stability

The desktop start screen now offers **Prepare and play**, **Preview cleanup** and **Play an export**. The playback clock waits for the first available frame. Saved files bypass cleanup and can return to the paused source. The CLI and desktop share output staging, destination checks, frame and audio validation and cancellation. In this checkout a local CPU copy of the desktop dependencies passed a 234-frame prepare, save and autoplay test with external package discovery disabled. CUDA still uses the existing shared Python dependencies. There is no independent installer.

### Viewing checks

- File exports hold up to twelve additional frames at 60 Hz. Suppress brief, interrupted edits, skip risky rink-level close-ups, and ease the opacity of longer runs across in-shot tracker loss or recovery. A cut flushes the queue. Each output uses only its own original and processed frame. This cannot smooth a changing foreground mask inside a continuous run.
- Dallas at Winnipeg used the native 1920×1080 master at 60000/1001, 18,076 frames. The original cleanup pass took 663.18 seconds during other work. The delivery encode applied the new transition rule to the saved decisions and estimated the replay angle from the source every sixth frame. The app evaluates each frame. The two paths can differ near a threshold. In-shot opacity jumps over 0.5 fell from 99 to zero. Of the 11,029 frames initially edited, 464 reverted to the original and 636 used partial opacity. A separate 324-frame app export of the blurred goalmouth replay passed the entire shot through. Visible ads in those original frames are expected.
- The final 301.568 s MP4 passed a full video and stereo audio decode. Five audio waveform checks against the source measured zero lag at 12 kHz. The 20 s offscreen Qt test of the final file presented all 1,200 frames at 59.94 fps. Pause, two seeks, frame 18,075 and return to source passed. This used a wall clock and disabled audio. Speaker, physical display and live capture were not tested.
- The 15.015 s Philadelphia goal, 11.511 s Philadelphia comparison and 16.700 s Winnipeg comparison also passed full decode. Boston audio matched within 2 ms of the requested in point. The Boston comparison uses an additional calibrated view added after the goal export. The Winnipeg comparison uses aligned 720p excerpts of the previous and new processors. These examples contain no manual frame painting.

### What improved and what remains

- Behind the Winnipeg net, warm-colour pixel samples on the projected boards fell from 1,636,954 to 999,544 during the first 403 frames. Absolute frame-to-frame change in that count fell from 95,541 to 65,882. The older board excursion metric worsened from 16,115 to 24,343, including several projections that sampled the crowd. No general reduction in pixel flicker is established.
- The fixed-screen test over the fast-moving centre crest reported 16,376 extra reversals. Registering both neighbours to the source with optical flow and affine alignment reduced the difference to 94 over 73 frames. Grey lettering samples in a separate 145-frame centre-ice test fell from 45,376 to 17,141. Earlier activation costs CPU time. The ice stage on the first 209 frames of that play rose from 7.51 to 11.33 ms median.
- In Boston, only light blue strokes matching a calibrated reference can override false detections of vertical glass posts. On the first 300 frames of a new sequence the old and new trackers both locked on 264 frames. Residual blue fell from 72,399 to 3,816 samples out of 245,456. The extra calibration in the comparison extended tracking to 300 frames. A broader neural cleanup candidate was excluded after errors on white jerseys.
- Remaining issues include logos at the edge of the glass, ice print beside the near-side posts, red remnants near the far net and incomplete cleanup of dark panels. The three evaluation-only recordings had unchanged camera-projected excursion counts of 1,651, 4,123 and 5,383. Real recordings lack ground-truth clean images.

### Verification and timing

Ruff, the protected files check, 288 CPU tests and 16 GPU tests passed. The original acceptance suite had 25 failures, 24 passes, one skip and one deselection. Failures cover removal, reconstruction, mean and tail flicker, and lock time. The separate mixed 600-frame evaluation of the underlying processor gave 76.98% coverage against 97% required, 13.59 dB against 30, mean flicker 14.56 against 1.0 and p99 of 196 against 10. One 35-pixel player lost one pixel. Passthrough coverage was 3.27%. No stale geometry or non-rink edits were reported. The evaluation runs the processor, outside the new export opacity logic.

The 234-frame Columbus test at 1280×720 used the RTX 3070 Laptop without ice tracking. Decode alone reached 265.7 fps and encode 344.5 fps. GPU-resident throughput was 32.4 fps with processing p50/p95/max of 25.562/56.430/414.411 ms. CUDA with host frames reached 33.9 fps with 31.892/35.700/39.662 ms. All 234 frames in each path exceeded 16.67 ms. See `bench/results/20261221-185154_3cd3a65.json`.

| CUDA with host frames, ms | p50 | p95 | Max |
|---|---:|---:|---:|
| Shot | 1.060 | 1.360 | 1.872 |
| Geometry | 6.502 | 7.400 | 9.669 |
| Glass | 0.240 | 2.991 | 3.334 |
| Foreground | 16.328 | 18.295 | 22.475 |
| Board lighting | 1.326 | 1.683 | 1.850 |
| Upload | 0.419 | 0.507 | 0.957 |
| Composite | 0.460 | 0.626 | 0.756 |
| Download | 5.016 | 5.439 | 6.109 |

## 2026-12-21 | Ice review, corner lettering and interruptions

### Scope

The local registry now loads 89 reviewed samples across the 22 development recordings. Eleven newly registered games account for 56 of those samples. The Boston goal recording gained two more. This is per-recording calibration. No network weights were changed during this pass. The new review dialog is optional and keeps per-export choices in memory. On a new game it samples at most 480 keyframes. The scan can suggest rink markings, so only the user can activate a suggested crop.

The board mask now checks repeated script, triangular print and warm edges. A fast-pan repair restores blurred equipment near a player blocking the yellow strip. A separate face check fills small enclosed gaps in the foreground mask. The glass tracker recognizes partial blue panels and follows the top edge of pale signs beneath the score. The ice tracker can acquire partially visible end-zone lettering and estimate separate lighting on either side of a glass rim. A game presentation on the boards no longer disables independent ice corrections. An export can bridge a missing rail measurement under a graphic only when adjacent rails agree and the current frame contains enough yellow. Reflections on a stationary reference get a narrower exclusion so nearby lettering stays hidden.

### Review on development recordings

- On the Stars at Jets export from 284 to 288 seconds, the number of source-confirmed maroon samples left in the end-board interior fell from 443,516 to 57,953 compared with the prior full export. The sum of absolute changes in this count between frames fell from 34,852 to 16,584. This measures one printed colour in one region over 240 frames. Some lettering remains immediately beside the official.
- On the Winnipeg scoreboard play, the old and new builds encoded with the same settings had 3,371 and 1,700 isolated brightness excursions in rows 40 through 154 at 640 by 360. In the same band on the late corner the result went from 2,720 to 3,241. The other Winnipeg end-zone sequence went from 5,609 to 5,564 in that band, but from 12,108 to 12,587 below it. This screen-space check counts a sample beyond the neighbouring range by over 30 luma levels when the original is within 12. It allows a 3 by 5 neighbourhood and cannot separate all player motion, encoding noise and mask changes. Flicker is still a release blocker.
- At 227.1 seconds in Jets at Blues, all 1,260 output frames could receive edits, previously 960 with the graphic gate. This count does not imply complete ad removal. The near side retains the partially cropped Pepsi and Ticketmaster signs. A spotlight over the right-hand Toyota logo still exposes a few flecks. During that light sweep the largest adjacent-frame change in dark sample count inside the logo box fell from 143 to 40 after the spotlight refinement.
- Boston retains the green emblem and some diagonal glass seams. The first 690 frames make up the wide shot in the reel, before the cut to the player.

### Verification

- Ruff and git diff whitespace checks passed. All 364 unit tests passed, including GPU cases. The protected verification manifest passed. The synthetic CPU acceptance run had 25 failures, 24 passes, one skip and one deselected test. The 600-frame mixed scenario measured 76.98% coverage against a 97% target and 14.5567 mean flicker against 1.0. Per-object retention, fidelity, high-percentile flicker and acquisition time also missed their thresholds. These gates are unchanged. The later reflection tweak is limited to active ice profiles, which those tests do not use.
- On the RTX 3070 Laptop the 234-frame 720p CBJ benchmark without a registered ice profile measured 36.0 fps resident and 23.9 fps using GPU processing with host frames. Concurrent tests can affect throughput. The 720p overtime export with ten samples measured 24.67 fps. Smooth 59.94 fps viewing requires advance rendering.
- Outputs passed full H.264 and stereo AAC decoding. The 1080p six-play reel is 3,600 frames. The synchronized comparison is 1,844 frames and the overtime sequence is 1,260 frames. Short audio correlation checks for all segments were within 6.5 ms of the sources. These are local development samples. No result here is a held-out accuracy estimate.

## 2026-12-21 | Earlier ice acquisition, corner stability and glass at the cut

### Product changes

- A registered or manually loaded ice profile enables bounded reverse verification in file exports. The front stage reads one picture ahead. The subsequent queue holds up to 64 pictures at 1080p and 16 at 4K. A print confirmed in three consecutive observations can seed earlier matches. Each one must agree with the original template, current board geometry, camera motion and score overlays. Recovery stops on missing evidence, overlap or a cut. The release taper caps edge opacity so two independent fades cannot compound.
- A pre-existing glass panel confirmed for ten consecutive observations can be cleaned from the opening picture. Later acquisitions keep the regular fade. The right edge of coloured signs can grow with confirmed ink, and a stable red stats strip below the clock gets extra protection.
- A supported red cap over a contrasting panel corrects the upper edge of the boards in steep corners. Warm lettering is distinguished from the red goal frame. Dark charcoal strokes on diagonal ice lettering and compact blue lettering get separate stick checks.
- Live tracking can overlap ice and glass work with foreground detection. The CPU compositor skips unused columns. Historical lettering checks preserve full-width alignment while sampling only needed columns.
- The local registry contains 94 reference crops for 22 recordings. The Boston green oval requires a tagged text sample. The Winnipeg profile includes two improved end-zone samples. The Jets at Blues profile adds the two prints by the spectator glass and two at the right goal. The high-speed near-side oval remains visible on a pan when preserving a shaft and the uprights takes precedence. A white glass detector and a dark board detector were held back after temporal regressions. No new model weights or held-out results.

### Aligned export check

The two prior exports were compared with the new full-frame videos at 640 by 360, one matched segment at a time. A sample counts when luma is more than 30 levels outside both neighbouring frames' range within a 3 by 5 area, while the original is within 12. This test measures isolated changes, can also respond to motion and compression, and misses slow fluctuations. One sample means one pixel in one frame. It is not a perceptual score. Inspect the actual plays.

| Play | Frames | Prior samples | New samples | Prior frames with at least 100 | New frames with at least 100 |
|---|---:|---:|---:|---:|---:|
| Boston goal | 690 | 2,930 | 2,944 | 0 | 0 |
| Winnipeg behind net | 240 | 5,411 | 6,296 | 9 | 11 |
| Winnipeg goal | 900 | 6,324 | 6,616 | 1 | 1 |
| Winnipeg second period | 480 | 2,589 | 2,800 | 2 | 2 |
| Winnipeg final corner | 570 | 14,163 | 4,483 | 35 | 1 |
| St. Louis overtime | 1,260 | 2,039 | 2,785 | 0 | 0 |
| Combined | 4,140 | 33,456 | 25,924 | 47 | 15 |

The check excludes the first and last picture of each play, leaving 4,128 evaluated frames. The improvement is concentrated in the late Winnipeg corner. Five clips had more isolated samples overall. Overtime gained near-side ice coverage and improved goal-area coverage, with more small changes around the glass. The worst frame across all six had 607 samples before and 345 now.

Reproduce the final corner comparison with the original, the previous 60-second reel and the new 48-second reel, using zero-based frame offsets.

~~~powershell
& .\.venv\Scripts\python.exe scripts/check_flashes.py $original $previous $updated --offsets 16903 3030 2310 --frames 570
~~~

### Verification and performance

- Ruff, whitespace and protected-file checks passed. The unit tests passed on 383 CPU and 16 GPU cases. The unchanged synthetic acceptance suite had 25 failures, 24 passes, one skip and one deselection. Mixed synthetic coverage was 77.02% against 97% and mean flicker was 14.5354 against 1.0. Other failures involved one pixel out of 35 on a player, fidelity, high-percentile flicker and acquisition. The passthrough control covered 3.27%.
- All four H.264 and stereo AAC deliveries decoded end to end at 60000/1001 fps. Their frame counts were 2,880, 1,260, 1,350 and 1,800. Sampled audio alignment was within 6.5 ms across 16 segments. The CBJ side-by-side control has no ice profile.
- RTX 3070 Laptop, 234 frames of CBJ, 1280 by 720 without ice. Decode alone measured 266.5 fps and encode alone 353.1 fps. Resident throughput measured 33.1 fps. The host-frame CUDA pipeline measured 35.3 fps. The two runs include different startup costs. CUDA stage times below are milliseconds.

| Stage | Median | p95 | Maximum |
|---|---:|---:|---:|
| Shot | 1.086 | 1.362 | 1.898 |
| Geometry | 5.461 | 6.443 | 9.593 |
| Glass | 0.006 | 3.512 | 4.255 |
| Foreground | 15.879 | 17.589 | 19.569 |
| Lighting | 1.291 | 1.625 | 1.891 |
| Upload | 0.424 | 0.497 | 0.746 |
| Composite | 0.462 | 0.613 | 1.054 |
| Download | 4.980 | 5.411 | 9.044 |

For 1,260 frames starting at 227.1 seconds in Jets at Blues with all 14 active samples, NVDEC to single-picture CUDA processing to NVENC measured 28.96 fps. Every decoded-to-encoded duration missed the 16.68 ms budget. The separate file export with reverse verification measured 26.30 fps. Use advance rendering for playback at the source rate.

| Timed operation on live path | Median ms | p95 ms | Maximum ms |
|---|---:|---:|---:|
| Shot | 3.972 | 8.705 | 52.194 |
| Geometry | 5.391 | 8.436 | 12.912 |
| Ice tracking | 5.303 | 7.667 | 30.109 |
| Glass | 0.016 | 7.472 | 11.240 |
| Wait for surface worker | 0.007 | 0.010 | 0.043 |
| Foreground | 16.139 | 26.649 | 555.004 |
| Board lighting | 1.018 | 1.571 | 2.287 |
| Board composite | 0.628 | 0.990 | 80.347 |
| Ice composite | 3.042 | 4.364 | 42.744 |
| Process | 30.082 | 51.132 | 620.391 |
| Decoded to encoded | 30.729 | 51.959 | 626.221 |

Surface tracking overlaps foreground work. Individual stage times are conditional on the operation running, and should not be summed.

## 2026-12-21 · Rink lines and the area above the net

A blue stripe could split a yellow kickplate and send the top of the replacement up into a bench. A narrow search near the last observation now has to find both edges again in the current frame. A separate gold-cap check applies to side views. A white score clock with a dark bottom rule no longer grows over nearby moving print. The compositor keeps the actual surface of a blue or red stripe only when paint continues onto the board. It rejects orange type and broad coloured backgrounds. It never draws a centre stripe across a blank board.

Repeated lettering above a goal is checked for gaps around the type, nearby sticks and foreground protection. A separate check recognises the light wave inside a black badge. Some badge fragments remain during occlusion. A shortened kickplate can no longer slice directly through a confirmed red ice logo at the edge when enough bright ice remains. The NVENC writer retains each submitted surface through packet return. This addresses a second source of short flashes when the export queue drains.

### Checks on the five plays

The previous versions were Game Night, On the Road and Overtime Update. Each row uses the corresponding segment in the completed 53.053 s Rinkside reel. The flash count uses scripts/check_flashes.py on aligned 640 × 360 luma. A frame counts if at least 100 samples briefly differ by over 30 levels from both neighbours while the same source samples differ by at most 12. The first and last frames of each play are excluded. Fast movement and compression can also trigger this measure.

| Play | Source start (s) | Frames | Flagged before | Flagged now | Blue samples intact before | Blue samples intact now |
|---|---:|---:|---:|---:|---:|---:|
| Dallas at Winnipeg, rush | 136 | 900 | 1 | 1 | 3/325 | 325/325 |
| Dallas at Winnipeg, net | 197 | 480 | 2 | 0 | — | — |
| New York at Philadelphia | 59.481 | 270 | 10 | 1 | — | — |
| Seattle at Nashville | 135.2901 | 270 | 49 | 5 | 23/194 | 194/194 |
| Winnipeg at St. Louis | 227.1 | 1,260 | 0 | 0 | 8/617 | 617/617 |

The blue audit used strong, visible source strokes bounded by yellow with an on-ice continuation. It checked the centre of each stripe in each eligible frame, requiring blue on more than 85% of sampled rows. Two stripes can contribute in one picture. This does not test occluded stripes. Many red lines in these feeds end at the kickplate. There were no comparable confirmed full red board stripes in this sample, so real-world red recall remains unmeasured.

The Dallas lettering check followed the middle 25–80% of the board height across 1080p source columns 990–1299 for 158 consecutive frames. Frames retaining more than ten dark text samples fell from 124 to zero, before assembly. A few other signs remain, including ice print and fragments near players in Philadelphia. No clean background was inferred behind overlapping equipment.

Both exports decoded completely with H.264 at 60000/1001 and AAC stereo. Rinkside includes upscaled 720p material. Rinkside Comparison has 1,500 frames and a 25.025 s running time. Comparisons use enlarged crops. Direct source audio matched in all 11 sampled excerpts at zero offset to the nearest 8 kHz sample. The work used development clips only. No held-out evaluation or model retraining was performed.

### Verification and performance

The protected manifest, Ruff, whitespace checks and 411 CPU and 16 GPU unit tests passed. Synthetic acceptance still returned 25 failures, 24 passes, one skip and one deselection. Mixed synthetic coverage reached 77.36% against 97%, PSNR 13.66 dB against 30, mean flicker 14.23 against 1, p99 196 against 10 and worst acquisition 75 frames against 6. The worst player change was 1 of 35 pixels. Passthrough reached 3.27% coverage.

RTX 3070 Laptop GPU, 234 CBJ frames at 720p. Separate decode and encode tests ran at 232.4 and 328.0 fps. Host-frame CUDA ran at 33.4 fps and resident CUDA at 32.3 fps. The registered 1,260-frame overtime replay through the live path ran at 27.34 fps, down from 28.96 in the preceding run. All 1,260 exceeded one 59.94 fps frame interval. File playback is still the recommended path. The timing run preceded the final clock-box refinement.

| Registered overtime stage (ms) | Median | p95 | Max |
|---|---:|---:|---:|
| Shot | 4.094 | 8.770 | 23.964 |
| Geometry | 5.258 | 8.695 | 10.818 |
| Ice | 5.196 | 7.494 | 16.908 |
| Glass | 0.015 | 8.240 | 12.210 |
| Wait for surface worker | 0.007 | 0.010 | 0.021 |
| Foreground | 17.558 | 27.037 | 281.711 |
| Board lighting | 1.018 | 1.435 | 2.166 |
| Board composite | 0.642 | 0.883 | 76.163 |
| Ice composite | 3.075 | 4.184 | 28.222 |
| Process | 34.540 | 50.332 | 312.205 |
| Decoded to encoded | 35.274 | 51.432 | 317.561 |

The surface worker overlaps foreground processing. Times include only frames where each operation ran. The full benchmark is recorded in bench/results/20261221-221903_3cd3a65.json.

## 2026-12-22 | Print memory for distant boards, and a first look at five new games

Goal: 97% coverage and mean flicker 1.0. Neither is reached.

- `printmem.py` remembers board print in board coordinates and compares it with sub-pixel alignment. The guard releases repeated print and keeps whatever stands in front of it. It runs only where the boards are under 32 px tall. The compositors now also cover the first and last board row fully.
- A release needs a clearer background score for dark pixels near a player and where the kick plate is hidden, and never happens within a pixel or two of recognised foreground. This followed lost stick and net pixels on seeds that were not used for tuning.
- A faint puck smear is believed only if it stands out from the sixth strongest smear in the picture. Without this rule, misaligned lettering was shaded as if it were a puck on real clips (NJ at 270p: 6.7% of the board, 2.1% with it).

### Synthetic, 480x270, CPU path, committed (49c954c) to new

Seed 0 baselines were measured on CUDA.

| Case | Coverage | Mean flicker | Foreground altered |
|---|---|---|---|
| mixed s0 | 0.815 to 0.887 | 11.59 to 10.33 | 0.00001 now |
| board_battle s0 | 0.835 to 0.913 | 4.50 to 4.56 | 0.00048 now |
| white_jerseys s0 | 0.665 to 0.916 | 11.55 to 5.25 | 0.00000 now |
| thin_objects s0 | 0.654 to 0.886 | 16.26 to 9.65 | 0.00000 now |
| fast_pan s0 | 0.695 to 0.894 | 26.43 to 14.35 | 0.00003 now |
| board_battle s6, unseen | 0.772 to 0.875 | 8.53 to 7.57 | 0.00000 to 0.00006 |
| thin_objects s6, unseen | 0.732 to 0.867 | 11.29 to 10.15 | 0.00010 to 0.00023 |
| white_jerseys s6, unseen | 0.787 to 0.912 | 9.22 to 6.26 | 0.00000 to 0.00000 |
| fast_pan s6, unseen | 0.748 to 0.871 | 24.82 to 18.24 | 0.00006 to 0.00042 |
| board_battle s2 | 0.679 to 0.787 | 12.18 to 11.55 | 0.00059 to 0.00226 (limit 0.002) |

- Safety is slightly worse than before on some seeds. Worst objects on seed 6 were a puck at 46% (9.8% worst object before) and a stick at 8.5% (2.2% before).
- With a perfect mask the present smooth surface still gives mean flicker of 0.75 to 2.60 depending on the scenario. Reaching 1.0 everywhere needs a different surface, not only a better mask.

### 720p

- The memory is off there, so 720p is unchanged apart from the edge rows. A fast puck darkens the board by about 5%, no more than a letter slightly out of register. With the memory on, summed puck loss on two thin_objects clips fell from 37.6 and 17.4 to 1.1 and 1.4, but 11% of the NJ boards were smudged, at roughly 14 ms more per frame (CPU, busy machine).

### Five new games (looked at only, no tuning)

Capitals at Leafs, Blue Jackets at Flyers, Blues at Panthers, Mammoth at Canucks and Hurricanes at Golden Knights. Fixed excerpts at 45, 120 and 200 s, 60 frames each at 720p, live path. Same findings in the committed and the new version:

- Part of the goal crossbar is painted over in Blues at Panthers near 120 s. Confirmed in a file export. This breaks the gameplay rule and predates this work.
- White board is painted over a player during a crossfade in Capitals at Leafs near 120 s.
- Boards in closer or steeper views are left untouched in 4 of 15 excerpts, with the ads in full view.

### Verification

- Protected files and Ruff passed, with 452 CPU and 22 GPU unit tests. Synthetic acceptance: 27 failures, 22 passes, one skip and one deselection (25 failures before). The two new failures are the per-object limit: 2 of 47 pixels of a stick in mixed and 1 of 20 pixels of a puck in thin_objects. Coverage, PSNR, both flicker limits and lock-on still fail in all five scenarios. `scripts/check.py` therefore exits 1.
- A three-second 1080p export decoded to 180 frames with matching audio length. Frames were inspected as stills. No clip was watched at playing speed.
- Speed at 720p could not be compared. The machine was at 65% CPU load from other programs, and three alternating runs of 150 CBJ frames gave 24.7, 25.5 and 27.9 fps for the new version and 26.4, 28.0 and 16.3 fps for the committed one. The memory adds roughly 6 to 8 ms per frame at 270p on the CPU.

## 2026-12-22 | Goal frame, rims around players, black jerseys

Replaces the numbers of the previous entry for the current code. Goal unchanged: 97% coverage, mean flicker 1.0. Neither is reached.

- **Crossbar.** The network scores the middle of the bar as background and recognises only parts near the posts. The history step then removed more. `goal_frame.py` finds the red outline by shape: a thin straight line that hangs together with recognised red paint reaching the bottom of the boards. It follows the line up to the posts. About 1 ms per frame, at every resolution. Red lettering above the bar, beyond a post, orange lettering and ribbons have tests.
- **Rims.** Where the print behind is known, a pixel beside a player that holds under 3% of the player's colour and under 1% of black is released. Thin recognised shapes (sticks) keep one more pixel on each side. This also cleared the two per-object failures of the previous entry.
- **Black jersey before a black ad.** Found at 640x360: the picture equals the remembered print, so parts of the player were painted white (30 damaged object-frames in mixed, 2 in the committed version). Black print above or below a player now needs a score under -6.2. That leaves 7, and costs up to 1.7 points of coverage.

### Synthetic, CPU path, committed (49c954c) to new

| Case | Coverage | Mean flicker | Worst object |
|---|---|---|---|
| mixed s0 | 0.815 to 0.884 | 11.59 to 10.34 | 0.8% |
| board_battle s0 | 0.835 to 0.914 | 4.50 to 4.63 | 0.3% |
| white_jerseys s0 | 0.665 to 0.895 | 11.55 to 5.09 | 0% |
| thin_objects s0 | 0.654 to 0.871 | 16.26 to 9.82 | 0% |
| fast_pan s0 | 0.695 to 0.887 | 26.43 to 15.11 | 0.2% |
| board_battle s7, unseen | 0.758 to 0.851 | 11.30 to 9.42 | 0% to 2.8% (3 of 106 px) |
| thin_objects s7, unseen | 0.816 to 0.860 | 11.65 to 11.47 | 50% in both (1 of 2 px) |
| white_jerseys s8, unseen | 0.563 to 0.893 | 15.46 to 6.87 | 0% to 0.3% |
| fast_pan s8, unseen | 0.681 to 0.824 | 22.35 to 17.97 | 0% in both |
| mixed s9, unseen (100 frames) | 0.751 to 0.862 | 20.77 to 16.12 | 81% to 60% (puck) |
| mixed s0, 640x360 | 0.774 to 0.868 | 14.23 to 11.64 | 2.9% to 36% (puck, 4 of 11 px) |

Seed 0 baselines at 480x270 and the 640x360 baseline were measured on CUDA. The 640x360 puck is lost for one frame, right after a cut that the detector missed.

### What stands between this and 97%

Uncleaned ad pixels were attributed one by one, before the rim rule. Within 3 px of a real object: 4.6 to 7.7% of the ad area, 2.6% in fast_pan. That alone exceeds the 3% budget in four of five scenarios. The cause is the outline of the network, about a pixel wide of the object on boards 16 px tall. Tuning rules trades it against sticks and pucks. A network with a sharper outline on distant boards is the next step. Flicker follows the same pixels.

### Real footage

- Blues at Panthers (development clip): crossbar and posts complete in the frames viewed at 45, 120 and 200 s, and in a six-second 1080p export with sound of matching length. Part of a red "W" stays where a player hides the left post.
- The four other new games were run again without tuning on the version before the black-print and post changes. Capitals at Leafs changed by at most 27 pixels in a frame, the others not at all.
- Still open: the paint-over during the crossfade in Capitals at Leafs, and untouched ads in close or steep views.

### Verification

- Protected files and Ruff passed, with 466 CPU and 22 GPU unit tests. Synthetic acceptance: 25 failures, 24 passes, one skip and one deselection, the same 25 as before this work (coverage, PSNR, mean and p99 flicker, lock-on). `scripts/check.py` exits 1.
- Speed at 1080p, synthetic mixed, alternating runs on a busy machine: 17.2 to 20.5 fps committed, 14.9 to 17.9 fps new. The 60 fps target fails in both. Measured before the black-print rule was added.
- Frames were inspected as stills. No clip was watched at playing speed.

## 2026-12-22 | Outline network, board light, crossfades, wrong detections

Training data, checkpoints and backups are in `D:\CleanFeed`. Goal unchanged: 97% coverage, mean flicker 1.0. Neither is reached.

- **Outline network** (`outline.py`, `outline.onnx`, 0.9 MB). On boards under 32 px high every picture pixel has a strip row of its own. A small network compares it with the remembered print and decides: keep the whole pixel or give it to the reconstruction. Trained on synthetic scenes only (1,260 recordings, seeds 1000 to 1069, 2000 to 2069, 3000 to 3069), threshold chosen on seeds 1100 to 1109. At 25 damaged object-frames there, ads left fell from 5.8% to 4.6% when the data was tripled. Longer training on the first third only overfitted, so more scenes are the lever. A pixel at least 80 levels away from all known print around it is always kept (cost 0.08 points, no object saved in the synthetic scenes, meant for real footage). A version that blended partly covered pixels damaged far more objects and was dropped.
- **Board light** (`light.py`). Brightness along the board is fitted to bare white gaps and gentle changes inside one-colour print. Colour error on synthetic scenes fell from 3.9-6.2 to 2.6-4.1 levels, on real bare board (Blues at Panthers) from 4.5 to 3.9 and 2.5 to 2.0, once up from 1.2 to 1.3.
- **Crossfades** are recognised and left alone. Two nearly identical wide views fading into each other are still missed.
- **Wrong detections.** In 3 to 8% of the sampled detections in five real games the "boards" were hardly taller than their kick plate: stripes on jerseys, the plate itself, a goal. All 12 samples looked at were wrong. Such detections are now rejected. No synthetic scene has any. The fault was noticed in Mammoth at Canucks, so that game is no longer untouched.
- **Board height** may not leap from one picture to the next (a yellow panel taken for the rail).
- **Goal posts** on distant boards are kept if their red paint runs on through the kick plate.
- The faint-smear redraw is off on distant boards. It saved no puck in three scenes and cost coverage.
- **Lowest possible flicker.** With a perfect outline and smooth paint the metric still gives 0.80 (board_battle), 1.14 (thin_objects, white_jerseys), 1.37 (fast_pan) and 1.46 (mixed). A limit of 1.0 can be met in one of five scenes.

### Synthetic, CPU path, previous working version to new

| Case | Coverage | Mean flicker |
|---|---|---|
| mixed s0 | 0.884 to 0.939 | 10.34 to 6.44 |
| board_battle s0 | 0.914 to 0.952 | 4.63 to 3.54 |
| white_jerseys s0 | 0.895 to 0.956 | 5.09 to 3.25 |
| thin_objects s0 | 0.871 to 0.946 | 9.82 to 5.67 |
| fast_pan s0 | 0.887 to 0.960 | 15.11 to 7.01 |
| mixed s31, unseen | 0.852 to 0.925 | 14.52 to 8.68 |
| board_battle s30, unseen | 0.921 to 0.958 | 5.26 to 3.07 |
| white_jerseys s30, unseen | 0.812 to 0.928 | 8.90 to 4.37 |
| thin_objects s30, unseen | 0.910 to 0.957 | 6.79 to 3.85 |
| fast_pan s30, unseen | 0.891 to 0.957 | 11.05 to 5.45 |

All game-protection limits pass on seed 0. Unseen: a 5 px puck lost for one frame (thin_objects s30; the previous version lost 10 of 12 px in another), and 112 of 408 px of a motion-blurred stick with about 4% opacity (mixed s31).

### Real footage, frames viewed as stills

- Blues at Panthers, 360p and 720p; Blue Jackets at Flyers, Capitals at Leafs, Hurricanes at Golden Knights and Mammoth at Canucks at 720p. Where boards are taller than 32 px the output is nearly the same as before. On small boards more print is gone (a whole Snickers sign), but letters touching a player or the goal still stay, once a little more than before.
- Still open: ads in close or steep views, a "Tropical Financial" sign on the glass replaced by a dark patch.

### Verification

- Protected files and Ruff passed, with 521 CPU and 22 GPU unit tests. Synthetic acceptance: 24 failures, 25 passes, one skip and one deselection. Lock-on in fast_pan passes for the first time. Coverage, PSNR and both flicker limits fail in all five scenarios, lock-on in four. `scripts/check.py` exits 1.
- Speed, CPU path, median per frame in three alternating runs: 32 to 37 ms before and 45 to 54 ms now at 480x270, 41 to 48 ms and 45 to 58 ms at 1280x720. GPU speed was not measured.
- No clip was watched at playing speed.

## 2026-12-22 | Close boards: print beside players

Reported by the owner: ads stay visible around players and referees, and sticks, heads and gloves must not suffer. The outline network of the last entry works only on boards under 32 px. On closer boards wide margins of the older rules were the final word.

- **Second network** (`close.py`, `close.onnx`, 444k parameters). It sees close boards with 64 rows and the print remembered at the same place, and corrects the older outline both ways: print beside players goes, and game that the older rules had erased comes back.
- **Trained on real broadcasts.** The pictures of a shot are laid over each other on the board. What stays is print, what differs is the game. That gave outlines for 364 shots of 22 games, plus 248 drawn scenes. Kings 3 Penguins 2, Mammoth 1 Hurricanes 0 and Oilers 5 Stars 1 were kept apart for choosing limits. All data is in `D:\CleanFeed\real`, none of it in the repository.
- **Safeguards, each measured on those three games.** Small holes inside a player are closed. A find away from everything the main network recognises needs its vote too (drops 38% of falsely restored print and 0.6% of restored game). Something white before bare white board is left alone. Goals, painted lines and score graphics stay protected.
- **Tried and dropped.** Running the distant-board network on shrunken strips (small gain, thinned the blue line). Comparing with known print only (11 to 19% of player pixels look the same). Letting the new network teach the print memory (no gain). More of the same training data (no gain in the last round).

### Real broadcasts, three games not trained on, offline on 1,143 strips

| | Before | Now |
|---|---|---|
| Visible print left on the strips | 16.5% | 2.7% |
| Visible game pixels wrongly erased | 8.2% | 5.7% |

The outlines come from the method above, so part of the erased share is error of the outlines themselves. 0.33% of the game pixels are lost that the previous version kept. These two rows were measured before later changes and not repeated with the final code: the vote for lone finds, the lower limit for the rest of a stick, running without the search for faint pucks, and the two corrections below.

### Synthetic 720p, CPU path, seeds never used before, 24 frames

| Case | Print left within 12 px of players | Stick pixels damaged | Player pixels damaged |
|---|---|---|---|
| thin_objects s51 | 9.0% to 4.8% | 0.13% to 0.02% | 0.24% to 0.20% |
| board_battle s52 | 12.8% to 11.0% | 12.34% to 3.30% | 0.15% to 0.17% |
| white_jerseys s53 | 22.9% to 13.5% | 0.58% to 0.21% | 0.07% to 0.05% |
| mixed s54 | 31.1% to 24.5% | 7.70% to 0.85% | 7.99% to 1.49% |

In thin_objects a puck before the boards is still erased in single frames (14% of puck pixels, 26% before).

### Found while looking at real clips, and corrected

- **Outdated print memory.** An ad that fades in over about 50 pictures behind a player left the old white board in memory at that spot. When the player moved on, the new ad there counted as an object and stayed visible. The memory now forgets covered places once the board around them has changed (`printmem.py`, `_outdated`). This rule also runs for distant boards. Two mixed scenes gave the same result with and without it there.
- **Guessed rink lines.** The edge of a red shirt in an ad was guessed to be a rink line, dropped by the older rules, and brought back by the new step. The older decision now stands.

### Real clips, 1080p export on the graphics card, two games not used for training

| Clip | Speed before | Speed now | Edited pixels that jump while the picture is still, before | Now |
|---|---|---|---|---|
| Hurricanes 1 Golden Knights 4, 10 s | 18.7 fps | 16.0 fps | 1.92% | 2.20% |
| Capitals 3 Leafs 0, 8 s | 30.3 fps | 22.2 fps | 3.76% | 3.15% |

Single pictures of both clips were compared at full size. Nobody has watched them at playing speed.

`scripts/check.py`: lint passes, 537 unit tests pass (23 more on the graphics card), 24 acceptance limits fail as before. The 60 fps limit fails too.

**Still open.** Logos the main network takes for a player come back whole when there is no reliable memory of them (NHL shield in the Capitals clip). Print stays around players when it was never seen without them. Red "GOAL" boards are left as they are.
