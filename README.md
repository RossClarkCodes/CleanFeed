# CleanFeed

*All the game. None of the noise.*

CleanFeed removes digitally inserted dasher-board advertising from hockey video. It runs on your own computer, in real time, and replaces the ads with plain white boards. Players, sticks, the puck, officials, nets and glass are left as they are. It works by precise image analysis and compositing; it does not generate video.

> **Status: V0.1, incomplete.** The engine, desktop app, benchmarks and verification suite all work. The engine does **not** yet meet the project's own acceptance thresholds on synthetic test footage, and it has not been validated on real broadcast footage. See [docs/DEVLOG.md](docs/DEVLOG.md) for measured results and known limitations.

## How it works (short version)

- **Finds the boards.** The yellow kick plate along the bottom of the boards fixes the board's lower edge in every frame. The top edge comes from the boards' known height relative to the kick plate.
- **Protects whatever is in front.** Anything crossing the kick plate or the top rail (players, sticks, nets) is protected. A learned model of how the boards look picks out anything that doesn't belong to them.
- **Paints a natural board.** A white board is synthesised with the arena's real lighting, steady from frame to frame.
- **Fails safe.** When it isn't confident, or right after a camera cut, the original frame passes through unchanged. Altering a gameplay pixel is treated as worse than leaving an ad visible.

## Requirements

- Windows 10/11, Python 3.12, FFmpeg on `PATH`
- For real-time use: an NVIDIA GPU (developed on an RTX 3070 Laptop, 8 GB) with a current driver. Without a GPU it runs on the CPU, much more slowly.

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

Process a file, optionally writing an original-vs-processed comparison alongside:

```powershell
.\.venv\Scripts\python.exe -m cleanfeed.cli process input.mp4 -o clean.mp4 --side-by-side compare.mp4
```

Desktop app (GPU install):

```powershell
.\.venv\Scripts\python.exe -m cleanfeed.app input.mp4
```

## Verify and benchmark

```powershell
.\.venv\Scripts\python.exe scripts/check.py
.\.venv\Scripts\python.exe bench/run_bench.py
```

`check.py` runs lint, unit tests and the acceptance suite. It currently fails on the acceptance thresholds; see Status above. CI runs on the CPU only and does not validate GPU performance.

## Disclaimer

- CleanFeed is an independent project. It is not affiliated with, endorsed by or sponsored by any league, team, broadcaster, streaming service or advertiser. Names of organisations appear only to describe the problem the project addresses.
- CleanFeed processes video that you already have, locally on your own computer. It does not download, record, redistribute or stream broadcast content. It does not circumvent DRM, HDCP, authentication or any other content-protection measure, and it is not designed to.
- You are responsible for making sure your use complies with the law where you live and with the terms of the services and content you use it with. Do not use it to create or distribute modified copies of content you do not have the rights to.
- No footage or broadcast images are included in this repository. The automated tests use synthetic, generated video with invented brand names.
- The software is provided "as is", without warranty of any kind; see the licence.

## Licence

[Apache License 2.0](LICENSE). Third-party dependencies keep their own licences. The desktop app uses PySide6 (LGPL-3.0), which is installed separately as a library, unmodified.
