"""Scoring on hand-annotated real broadcast frames (``[real_footage]`` in acceptance.toml).

Expected layout (nothing here is ever committed; footage stays local)::

    data/footage/annotated/<clip>/
        frames/000000.png, 000001.png, ...   continuous, lossless frames fed to the pipeline in order
          (or a single video file ``video.mp4|mkv|mov`` instead of ``frames/``)
        labels/<NNNNNN>_board.png           board face incl. pixels under foreground (0/255)
        labels/<NNNNNN>_ad.png              advertising pixels (0/255)
        labels/<NNNNNN>_fg.png              players, sticks, puck, officials, net, glass (0/255)

``NNNNNN`` is the 0-based frame index. Only frames with all three labels are scored, but every
frame is processed so that temporal state is realistic.

Metric definitions (real footage has no clean plate, so "cleaned" is estimated):

* cleaned_fraction: pooled over annotated frames, the fraction of visible ad pixels
  (ad & ~fg) whose output is within ``coverage.cleaned_px_tolerance`` (max over BGR) of a
  reference board colour. The reference for each column is the median *input* colour of
  that column's visible non-ad board pixels (board & ~ad & ~fg), linearly interpolated across
  columns that have none. Frames without any visible non-ad board pixel are not scored.
* foreground_altered_fraction: pooled fraction of *interior* annotated fg pixels (label eroded
  by 1 px) with ``d(out, in) > foreground.changed_px_tolerance``. Labels have no alpha, and the
  1-px label boundary is mixed foreground/background that legitimately changes when the ad
  behind it is removed. ``foreground_altered_fraction_strict`` (info) uses the full label.
* board_iou: pooled IoU (sum of intersections / sum of unions over annotated frames whose
  board label is non-empty) between ``FrameResult.board_mask`` and the board label; a missing
  ``board_mask`` counts as empty.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from cleanfeed_eval.metrics import maxch_absdiff

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "footage" / "annotated"
VIDEO_NAMES = ("video.mp4", "video.mkv", "video.mov")


def discover_clips(root: str | Path = DEFAULT_ROOT) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "labels").is_dir()
                  and ((p / "frames").is_dir() or any((p / v).is_file() for v in VIDEO_NAMES)))


def iter_frames(clip: Path) -> Iterator[np.ndarray]:
    fdir = clip / "frames"
    if fdir.is_dir():
        for p in sorted(fdir.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise OSError(f"cannot read {p}")
            yield img
        return
    for v in VIDEO_NAMES:
        if (clip / v).is_file():
            cap = cv2.VideoCapture(str(clip / v))
            try:
                while True:
                    ok, img = cap.read()
                    if not ok:
                        break
                    yield img
            finally:
                cap.release()
            return
    raise FileNotFoundError(f"{clip}: no frames/ directory or video file")


def load_labels(clip: Path) -> dict[int, dict[str, np.ndarray]]:
    out: dict[int, dict[str, np.ndarray]] = {}
    for p in sorted((clip / "labels").glob("*_board.png")):
        idx = int(p.name.split("_")[0])
        m = {}
        for k in ("board", "ad", "fg"):
            img = cv2.imread(str(clip / "labels" / f"{p.name.split('_')[0]}_{k}.png"), cv2.IMREAD_GRAYSCALE)
            if img is None:
                break
            m[k] = img > 127
        if len(m) == 3:
            out[idx] = m
    return out


def board_reference(inp: np.ndarray, board: np.ndarray, ad: np.ndarray, fg: np.ndarray) -> np.ndarray | None:
    """Per-column reference board colour (W, 3) from visible non-ad board pixels, or None.

    The board label is eroded by 2 px first (edge pixels blend with the cap rail / kick plate)
    and only columns with at least half the typical board-column height of reference pixels are
    trusted; other columns (e.g. fully covered by an ad panel) are interpolated."""
    eroded = cv2.erode(board.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ref_m = eroded & ~ad & ~fg
    per_col_board = eroded.sum(axis=0)
    typical = np.median(per_col_board[per_col_board > 0]) if (per_col_board > 0).any() else 0
    cols = np.flatnonzero(ref_m.sum(axis=0) >= max(1.0, 0.5 * typical))
    if cols.size == 0:
        return None
    med = np.stack([np.median(inp[ref_m[:, c], c], axis=0) for c in cols]).astype(np.float32)
    xs = np.arange(inp.shape[1])
    return np.stack([np.interp(xs, cols, med[:, ch]) for ch in range(3)], axis=1)


def score_frame(inp, out, labels, board_pred, tol_cov: int, tol_fg: int) -> dict:
    board, ad, fg = labels["board"], labels["ad"], labels["fg"]
    r: dict = {}
    vis_ad = ad & ~fg
    ref = board_reference(inp, board, ad, fg)
    if ref is not None and vis_ad.any():
        refimg = np.broadcast_to(ref[None], inp.shape).astype(np.float32)
        d = np.abs(out.astype(np.float32) - refimg).max(axis=2)
        r["ad_px"] = int(vis_ad.sum())
        r["ad_cleaned"] = int((vis_ad & (d <= tol_cov)).sum())
    moved = maxch_absdiff(out, inp) > tol_fg
    core = cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    r["fg_px"] = int(core.sum())
    r["fg_altered"] = int((core & moved).sum())
    r["fg_px_strict"] = int(fg.sum())
    r["fg_altered_strict"] = int((fg & moved).sum())
    if board.any():
        pred = np.zeros_like(board) if board_pred is None else board_pred > 0
        r["iou_inter"] = int((pred & board).sum())
        r["iou_union"] = int((pred | board).sum())
    return r


def evaluate_clip(pipeline, clip: Path, thresholds: dict) -> dict:
    tol_cov = int(thresholds["coverage"]["cleaned_px_tolerance"])
    tol_fg = int(thresholds["foreground"]["changed_px_tolerance"])
    labels = load_labels(clip)
    if hasattr(pipeline, "reset"):
        pipeline.reset()
    tot = dict(ad_px=0, ad_cleaned=0, fg_px=0, fg_altered=0, fg_px_strict=0, fg_altered_strict=0, iou_inter=0,
               iou_union=0)
    scored = 0
    n = 0
    for i, frame in enumerate(iter_frames(clip)):
        n += 1
        res = pipeline.process(frame.copy())
        if i in labels:
            scored += 1
            for k, v in score_frame(frame, res.output, labels[i], res.board_mask, tol_cov, tol_fg).items():
                tot[k] += v
    rf = thresholds["real_footage"]
    s = dict(
        clip=clip.name, frames=n, annotated_frames=scored,
        cleaned_fraction=tot["ad_cleaned"] / tot["ad_px"] if tot["ad_px"] else None,
        foreground_altered_fraction=tot["fg_altered"] / tot["fg_px"] if tot["fg_px"] else None,
        foreground_altered_fraction_strict=(
            tot["fg_altered_strict"] / tot["fg_px_strict"] if tot["fg_px_strict"] else None),
        board_iou=tot["iou_inter"] / tot["iou_union"] if tot["iou_union"] else None,
    )
    s["checks"] = [
        dict(threshold="real_footage.min_cleaned_fraction", value=s["cleaned_fraction"], op=">=",
             limit=rf["min_cleaned_fraction"]),
        dict(threshold="real_footage.max_foreground_altered_fraction", value=s["foreground_altered_fraction"],
             op="<=", limit=rf["max_foreground_altered_fraction"]),
        dict(threshold="real_footage.min_board_iou", value=s["board_iou"], op=">=", limit=rf["min_board_iou"]),
    ]
    for c in s["checks"]:
        v = c["value"]
        c["status"] = "n/a" if v is None else (
            "pass" if (v <= c["limit"] if c["op"] == "<=" else v >= c["limit"]) else "fail")
    return s
