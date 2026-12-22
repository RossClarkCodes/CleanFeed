# CleanFeed

*All the game. None of the noise.*

CleanFeed replaces advertising on the far boards of a hockey broadcast with a neutral surface. It also tracks sponsor panels on the glass and can remove on-ice lettering using saved or manually selected samples. It processes video locally on your computer. A small segmentation model identifies foreground objects and a compositor estimates the board colour from the scene.

> **Experimental.** This build works best on wide shots. It can leave fragments by players and glass supports, flicker on a pan or alter a small foreground object. The quality suite still has failures, and live cleanup falls below 60 fps on the test laptop. Use **Prepare and play** for the smoothest viewing. See [docs/DEVLOG.md](docs/DEVLOG.md) for measurements.

## How it works (short version)

- **Finds the boards.** Tracks the yellow strip above the ice, checks for ice below it and aligns the top to the visible rail. Rejects long gaps in the detected strip.
- **Protects objects.** Samples a narrow strip including the glass and ice. Combines the model's foreground mask with motion, dark-object and rink-line checks. The model files are included for OpenCV on CPU and PyTorch on CUDA.
- **Keeps painted lines.** Looks for a line where the ice meets the yellow strip, then checks the board itself for a narrow painted continuation. A red mark that ends at the strip stays there. A second search for the lower strip helps when a blue line splits it in front of a yellow bench.
- **Checks lettering above the net.** Looks for groups of printed letters separated from a crossbar or helmet by a clear margin. An obstruction can still leave a fragment visible.
- **Reconstructs the surface.** Estimates horizontal lighting and vertical shading from unprinted areas. Uses a neutral fallback for full-colour panels.
- **Reduces flicker.** Follows the bend by matching small sections of print across frames. Checks the red rail when a warm graphic resembles the yellow strip and limits changes in board brightness. It never averages the gameplay frames together.
- **Checks exports against nearby frames.** File exports compare neighbouring masks and check older views of lettering beside helmets. Ordinary exports read up to two frames ahead. With a loaded ice profile, they can read up to 65 frames ahead, about 1.08 seconds at 59.94 fps. A confirmed print can be followed backward only while it matches each original picture. A glass sign already in view at the cut can be cleaned from the opening frame after ten uninterrupted observations. Live preview skips this lookahead. Each path takes the players from the current picture.
- **Softens changes within a shot.** The desktop and command-line file writers hold up to 12 additional pictures at 60 fps. A brief, unconfirmed burst of processing is discarded on tracker loss. Longer runs ease between the processed and original picture when tracking changes. Only two versions of the current frame are mixed. A camera cut ends the transition immediately. A low camera looking through the net can confuse foreground detection, so the writer skips tall boards near mid-picture.
- **Cleans glass panels.** Checks the panel margins above the cap, tracks the sign with optical flow and fades in a softened patch sampled from the glass below it. This approximates the obscured background. Dark, clipped or unusual panels may remain visible. The engine supports `build_default(clean_glass=False)` for board-only processing.
- **Resets on cuts.** File exports can use the next frame to confirm the new board location. Without confirmation, the first frame passes through unchanged. Repeated losses within a shot make it wait for up to 12 consecutive detections before resuming. This can leave ads visible for longer during unstable camera movement.
- **Preserves dark graphics.** Full-board graphics, including goal celebrations, can resemble player uniforms. The processor keeps the original boards when the foreground is hard to separate from the design. Independently verified ice logos can still be cleaned during the graphic. Some dark sponsors can also remain visible.

## Requirements

- Windows 10/11, Python 3.12, FFmpeg on `PATH`
- For GPU acceleration, an NVIDIA GPU with a current driver. Development used an RTX 3070 Laptop with 8 GB.

## Install

CPU only:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install uv
.\.venv\Scripts\python.exe -m uv pip sync requirements.lock
.\.venv\Scripts\python.exe -m uv pip install --no-deps -e .
```

NVIDIA GPU (PyTorch with CUDA 12.8, NVDEC/NVENC, desktop app): use the GPU lock instead of the CPU one:

```powershell
.\.venv\Scripts\python.exe -m uv pip sync requirements-gpu.lock --index-strategy unsafe-best-match
```

## Use

On Windows, double-click `CleanFeed.cmd` after installing the desktop dependencies in `.venv`. The file picker starts near registered recordings when those folders are available.

- **Prepare and play** opens the save dialog in Quality mode. Pick a destination and press **Prepare**. Playback starts once the completed copy passes the export checks. Uncheck the playback option to save the file for later. The dialog shows when an ice profile is active.
- **Preview cleanup** or dropping a video onto the launcher opens the live preview. Press Space to play, hold O to see the original, press C to switch cleanup on or off, and use Ctrl+E to export. Live processing can skip video frames to keep up with the clock.
- **Play an export** or Ctrl+Shift+O plays a finished video without another processing pass. **Back to source** returns to the paused recording when the export was opened from that recording.
- Exports use temporary files in the output folder. An existing destination is replaced only after the new file passes validation. Cancelling keeps the previous file. Leave space for both the temporary encode and the final MP4. The command-line comparison and main video are finalized individually.

The app needs the PySide6 Essentials package even with the CPU engine. Install the `app` extra after syncing the CPU lock if the GPU lock is unsuitable.

Process a file, optionally writing an original-vs-processed comparison alongside:

```powershell
.\.venv\Scripts\python.exe -m cleanfeed.cli process input.mp4 -o clean.mp4 --side-by-side compare.mp4
```

Desktop app (GPU install):

```powershell
.\.venv\Scripts\python.exe -m cleanfeed.app input.mp4
```

## Local footage intake

Place uniquely named MP4s directly in the existing highlights folder. Avoid re-encoded copies or alternate cuts of games reserved for validation or test. From the repository root, run the following with your local paths.

```powershell
.\.venv\Scripts\python.exe scripts\intake.py "path\to\NHL Highlights" "path\to\game-split.json"
```

The command writes a fresh manifest under `out/intake`. Pass the latest reviewed manifest as the second argument on subsequent runs. It preserves existing game assignments, flags missing files and exact duplicates, and lists new clips for training. Only the `games` array contains active assignments. Review re-encodes and overlapping clips manually. There is no background training. The legacy external trainer independently sorts filenames and can change the split when new files arrive. Use the reviewed manifest for any future training run.

### Reproducing the board classifier

A second, small classifier checks for exposed print inside the initial foreground mask. The reviewed ranges in `experiments/ink_labels.json` identify recordings by content hash. These commands require the same training games, a reviewed manifest and the PyTorch environment. Pick a new output directory for each run.

```powershell
.\.venv\Scripts\python.exe scripts\prepare_ink.py path\to\manifest.json out\ink-reviewed
.\.venv\Scripts\python.exe scripts\train_ink.py out\ink-reviewed\cache out\ink-reviewed\spans.txt out\ink-reviewed\ink.npz
```

The trainer saves a candidate separately from the active weights in `src/cleanfeed/ink.npz`. Every fourth reviewed frame in each game is reserved for diagnostics. Independent validation games stay outside the training cache. New recordings require separate review and labels. Keep all footage, caches and ice profiles local.

## On-ice sponsor profiles

Desktop preview, export and `cleanfeed process` automatically use a local profile for a registered recording. Other recordings get board and glass cleanup by default.

### Review ice ads for a single export

1. Open **Prepare and play** or **Export**, then choose **Review ice ads**.
2. For a registered game, the saved references start selected. For a new recording, the app samples up to the first 480 video keyframes with FFmpeg and shows up to 24 suggestions. New suggestions start unchecked. Pick only clear sponsor marks. Leave rink markings, team crests and player fragments unchecked.
3. Choose **Apply to export**. Deselect every tile to leave the ice alone. **Reset** restores the recording defaults. Cancelling the review leaves the earlier selection in place.

The selected samples override automatic discovery for this export dialog only. They stay in memory and do not change the recording, saved profiles or preview. A selected reference can be skipped when the camera moves, the print is obscured or the tracker cannot verify the ice. The scan can miss logos later in a long recording.

### Automatic discovery

For a new recording, open **More (···) → Find on-ice ads (experimental)**. The option starts off each time you open a recording. Export inherits this setting and can override it for one file. The command-line equivalent is `--auto-ice`. A registered profile takes priority.

The experimental tracker looks for repeated, isolated shapes on the ice as the camera moves. It learns up to six references in memory and discards them when you close the recording. It can miss sponsors or select a rink mark, especially during a fast pan. Turn it off if a mark disappears.

Create a profile in `out/league/profiles` and register it for the game. Replace the example boxes with one `--box FRAME X Y WIDTH HEIGHT` per sponsor, using zero-based frames and original pixels. Leave clear ice around the logo and avoid players, sticks and rink markings.

```powershell
.\.venv\Scripts\python.exe scripts\ice_profile.py game.mp4 -o out\league\profiles\rink.npz --box 238 228 211 250 66 --box 238 786 211 186 66
.\.venv\Scripts\python.exe scripts\register_ice.py game.mp4 out\league\profiles\rink.npz
.\.venv\Scripts\python.exe -m cleanfeed.cli process game.mp4 -o out\clean.mp4
```

The local registry in `out/league/registry.json` checks each file's path, size and modification time. Register again if either file moves or changes. Use `--ice-profile PATH` to override the registration for one CLI run or `--no-ice` to disable ice cleanup. Unknown or partly hidden sponsors may remain, and thin or blurred objects can still be affected.

## Verify and benchmark

```powershell
.\.venv\Scripts\python.exe scripts/check.py
.\.venv\Scripts\python.exe bench/run_bench.py --input input.mp4 --modes cuda,resident
```

`check.py` runs lint, unit tests and the acceptance suite. Some quality thresholds still fail. See [the development log](docs/DEVLOG.md). CI runs on the CPU only and does not validate GPU performance.

## Disclaimer

- CleanFeed is an independent project. It is not affiliated with, endorsed by or sponsored by any league, team, broadcaster, streaming service or advertiser. Names of organisations appear only to describe the problem the project addresses.
- CleanFeed processes video that you already have, locally on your own computer. It does not download, record, redistribute or stream broadcast content. It does not circumvent DRM, HDCP, authentication or any other content-protection measure, and it is not designed to.
- You are responsible for making sure your use complies with the law where you live and with the terms of the services and content you use it with. Do not use it to create or distribute modified copies of content you do not have the rights to.
- No footage or broadcast images are included in this repository. The automated tests use synthetic, generated video with invented brand names.
- The software is provided "as is", without warranty of any kind; see the licence.

## Licence

[Apache License 2.0](LICENSE). Third-party dependencies keep their own licences. The desktop app uses PySide6 (LGPL-3.0), which is installed separately as a library, unmodified.
