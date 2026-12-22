"""Rebuild the local board-exposure training cache from reviewed training games.

Run with the intake manifest and a new output directory. Pass OUTPUT/cache
and OUTPUT/spans.txt to scripts/train_ink.py. Keep the cache private.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from cleanfeed.foreground import kickplate_occlusion
from cleanfeed.frames import CpuFrame
from cleanfeed.pipeline import build_default

LABELS = Path(__file__).resolve().parents[1] / "experiments" / "ink_labels.json"


def extract(pipe, path, number):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, number):
            raise ValueError(f"Cannot seek to frame {number}")
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot decode frame {number}")
    finally:
        cap.release()
    if frame.shape[1] != 1280:
        frame = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    # The annotations were reviewed on quality-95 JPEG previews. Reproduce
    # that round trip in memory before estimating the board's coordinates.
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("Cannot reproduce the annotated preview")
    access = CpuFrame(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
    pipe.reset()
    g = pipe._front(access)["g"]
    if g is None or g.confidence < pipe.conf_on or g.width < 860 or np.median(g.kick_top - g.board_top) > 125:
        raise ValueError(f"Board geometry no longer matches the review criteria at frame {number}")
    # Stop at the baseline guard logits, before the learned ink filter.
    # This also works when the ink weights have not yet been trained.
    _, score = pipe.guard._predict(access, g)
    return dict(context=pipe.guard.context.astype(np.uint8), score=score.astype(np.float32),
                occ=kickplate_occlusion(access, g), height=g.kick_top - g.board_top)


def prepare(manifest, output, labels=LABELS):
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    games = json.loads(labels.read_text(encoding="utf8"))
    folder = Path(data["folder"]).resolve()
    train = {row["sha256"]: row["file"] for row in data["games"] if row["split"] == "train"}
    reserved = {row["sha256"] for row in data["games"] if row["split"] != "train"}
    paths = {}
    for game in games:
        digest = game["sha256"]
        if digest not in train or digest in reserved:
            raise ValueError(f"Game {game['id']} is missing or outside the training split")
        path = (folder / train[digest]).resolve()
        if path.parent != folder:
            raise ValueError("Expected a direct child of the intake folder")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Contents changed for training game {game['id']}")
        paths[digest] = path

    cv2.setNumThreads(1)
    pipe = build_default("cpu", clean_glass=False)
    output.mkdir(parents=True, exist_ok=False)
    cache = output / "cache"
    cache.mkdir()
    spans = []
    for game in games:
        for row in game["samples"]:
            key = f"{game['id']:02d}-{row['sample']:02d}"
            values = extract(pipe, paths[game["sha256"]], row["frame"])
            with (cache / f"{key}.npz").open("xb") as stream:
                np.savez_compressed(stream, **values)
            spans.append(f"{key} {row['spans']}\n")
    with (output / "spans.txt").open("x", encoding="utf8") as stream:
        stream.writelines(spans)
    print(f"Prepared {len(spans)} reviewed frames from {len(paths)} training games in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.manifest, args.output)
