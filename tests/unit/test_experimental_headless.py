"""Generated tests for the headless diagnostic; no broadcast images or fixtures."""

import contextlib
import json
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cleanfeed.api import FrameResult
from cleanfeed.experimental_headless import (
    MotionWitness,
    _panel,
    _upper_motion,
    _write_new,
    compare,
    main,
    native_frames,
    verified_baseline,
)


class HeadlessUnitTests(unittest.TestCase):
    def test_stock_change_outside_detected_board_is_withheld(self) -> None:
        src = np.zeros((20, 32, 3), np.uint8)
        bad = src.copy()
        bad[0, 0] = 175
        mask = np.zeros(src.shape[:2], np.uint8)
        mask[3:10, 3:10] = 255
        result = FrameResult(output=bad, edited=True, confidence=1.0, board_mask=mask)
        view, status, changed = verified_baseline(src, result)
        self.assertIs(view, src)
        self.assertIn("WITHHELD", status)
        self.assertEqual(changed, 1)
        good = src.copy()
        good[4, 4] = 175
        result.output = good
        view, status, changed = verified_baseline(src, result)
        self.assertTrue(np.array_equal(view, good))
        self.assertEqual(status, "EDITED / NOT VALIDATED")
        self.assertEqual(changed, 1)
        result.shot_cut = True
        self.assertIs(verified_baseline(src, result)[0], src)

    def test_two_textured_motion_tiles_agree_and_flat_tiles_do_not(self) -> None:
        rng = np.random.default_rng(1117)
        prior = rng.integers(10, 231, (360, 640), np.uint8)
        now = cv2.warpAffine(prior, np.float32([[1, 0, 4], [0, 1, -2]]), (640, 360))
        self.assertEqual(_upper_motion(prior, now, 132), (4.0, -2.0))
        clear = np.full_like(prior, 170)
        self.assertIsNone(_upper_motion(clear, clear, 132))

    def test_third_pane_keeps_original_bytes_before_encoding(self) -> None:
        src = np.full((720, 1280, 3), 150, np.uint8)
        alt = np.full_like(src, 180)
        pane = _panel(src, alt, 10, "EDITED / NOT VALIDATED", MotionWitness().update(src), 12)
        self.assertTrue(np.array_equal(pane[91:451, :640], pane[91:451, 1280:]))
        self.assertFalse(np.array_equal(pane[91:451, :640], pane[91:451, 640:1280]))

    def test_exclusive_write_preserves_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison.mp4"
            _write_new(path, b"original bytes")
            with self.assertRaises(FileExistsError):
                _write_new(path, b"different bytes")
            self.assertEqual(path.read_bytes(), b"original bytes")

    def test_wrong_source_count_is_rejected_before_analysis(self) -> None:
        with self.assertRaises(ValueError):
            compare(np.empty((1, 720, 1280, 3), dtype=np.uint8), 0, 12)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and ffprobe are needed")
class HeadlessGeneratedVideoTest(unittest.TestCase):
    def test_real_cli_generated_source_without_repaint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            original, diagnostic = p / "generated.mp4", p / "comparison.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24",
                    "-frames:v", "39", "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast",
                    str(original),
                ],
                check=True,
                timeout=40,
                stdin=subprocess.DEVNULL,
            )
            before = original.read_bytes()
            _, pts_first = native_frames("ffmpeg", original, 0)
            _, pts_next = native_frames("ffmpeg", original, 2)
            self.assertEqual(pts_next[0], pts_first[2])
            with self.assertRaises(ValueError):
                native_frames("ffmpeg", original, 4)
            disguised = p / "disguised.mp4"
            disguised.write_text(f"ffconcat version 1.0\nfile '{original.as_posix()}'\n")
            with self.assertRaises(subprocess.CalledProcessError):
                native_frames("ffmpeg", disguised, 0)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                status = main([str(original), "--start-frame", "2", "--fps", "15", "--output", str(diagnostic)])
            self.assertEqual(status, 0)
            self.assertEqual(original.read_bytes(), before)
            self.assertTrue(diagnostic.read_bytes()[4:8] == b"ftyp")
            self.assertFalse(json.loads(buffer.getvalue())["experimental_repaint_enabled"])
            self.assertEqual(json.loads(buffer.getvalue())["comparison_fps"], 15)
            self.assertEqual(buffer.getvalue().count('"experimental_changed_pixels": 0'), 36)


if __name__ == "__main__":
    unittest.main()
