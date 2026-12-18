# Experimental headless diagnostic

This opt-in command compares 36 consecutive frames from a local video. It does **not** validate ad removal, change the default CleanFeed engine, or repaint frames in the experimental pane. No camera control, operator interface, download, upload, or dataset is involved.

## Run

Install CleanFeed's CPU dependencies as described in the repository README. Put FFmpeg (with `libx264`) and `ffprobe` on PATH.

```console
python -m cleanfeed.experimental_headless input.mp4 --start-frame 0 --output diagnostic.mp4
```

- Use a local 1280×720 MP4, MOV, MKV, WebM, or AVI you have permission to process. The first video stream needs at least 36 frames from the requested zero-based decoded ordinal.
- Optional `--fps 6`, `--fps 12` (default), `--fps 15`, or `--fps 24` sets the comparison playback speed independently of the source. There is no audio.
- The command decodes from the beginning rather than seeking to an approximate keyframe. Large start ordinals may take a while; the upper bound is 60,000. Use a shorter local source when testing distant scenes. FFmpeg is restricted to supported local containers and file/pipe protocols.
- The output directory must already exist. The output is verified in memory before a single exclusive file write. Existing files are never overwritten and the input is left unchanged.
- Standard output is a JSON diagnostic with per-frame Stock proposed pixel changes, cut state, diagnostic gate, and the decoded timestamp range in decoder units. These are not ground-truth cleanup or preservation scores.

## What the panes mean

| Pane | Meaning |
| --- | --- |
| Original | Unedited input, scaled for the comparison. |
| Stock baseline | Current default CPU pipeline on the same original frames with chronological warm-up starting at the first selected frame, not hidden preceding frames. Its edits are **not validated**. If its output changes bytes outside its own inferred board region or on a detected cut, the pane shows the original and says the edit was withheld. |
| Experimental gate | The original frame, always. Two disjoint textured regions above the estimated boards must agree on camera motion, and the estimated rails must agree with that transform. A positive pan flag is preliminary camera evidence, not permission to paint. |

The diagnostic intentionally does not enable the research repaint candidate. The candidate has failed independent generated tests for useful coverage and has not been validated on real footage. It can decline stationary or slow camera shots; a real pan, inferred board region, or bright-looking board cannot prove that a puck, stick, person, or true blank surface is safe to edit.

## Generated test

```console
python -m unittest discover -s tests/unit -p test_experimental_headless.py
```

The tests use generated images and clips only. They check bypass, Stock-mask bounds, frame ordinal selection, output verification, and no-overwrite behavior. They are not the project's acceptance suite.
