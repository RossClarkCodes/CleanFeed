"""Drive the real app on a clip: screenshots + measured playback numbers.

    python -m cleanfeed.app.selftest data/footage/dev/synthetic_pan_from_still.mp4 --out out/app_screens

Plays with the audio device as master clock but muted. Prints JSON with display fps, dropped
frames, processing ms p50/p95, paint ms, decode-to-present latency and video-vs-audio-clock offset.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from .modes import Quality, View
from .window import MainWindow


def pump(app: QApplication, seconds: float, until=None) -> bool:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        app.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.001)
    return until() if until is not None else True


def measure(app: QApplication, w: MainWindow, view: View, mode: Quality) -> dict:
    e = w.engine
    w.set_view(view)
    w.set_mode(mode)
    e.seek(0.0, playing=False)
    pump(app, 1.0, lambda: e.current is not None and e.current.pts == 0.0)
    pump(app, 0.4)
    e.log = []
    d0 = e.dropped_total
    paint0 = len(w.view.paint_ms.samples)
    w.view.paint_ms.seconds = 1e9
    t0 = time.perf_counter()
    e.play()
    pump(app, 30, lambda: e.finished)
    wall = time.perf_counter() - t0
    log = [r for r in e.log if r["playing"]]
    e.log = None
    paints = [v for _, v in list(w.view.paint_ms.samples)[paint0:]]
    w.view.paint_ms.seconds = 2.0
    off = np.array([(r["clock"] - r["pts"]) * 1e3 for r in log])
    proc = np.array([r["proc_ms"] for r in log if r["proc_ms"] is not None])
    e2e = np.array([r["e2e_ms"] for r in log if r["e2e_ms"] is not None])
    span = (log[-1]["t"] - log[0]["t"]) if len(log) > 1 else wall

    def pct(a, q):
        return round(float(np.percentile(a, q)), 2) if len(a) else None

    return {
        "view": view.value, "mode": mode.value, "device": e.device, "gpu_resident": e.resident,
        "clock": getattr(e.clock, "kind", "?"), "display_backend": w.view.backend,
        "source_frames": w.source.frames, "presented": len(log), "wall_s": round(wall, 2),
        "display_fps": round((len(log) - 1) / span, 2) if len(log) > 1 else 0.0,
        "dropped": e.dropped_total - d0,
        "proc_ms_p50": pct(proc, 50), "proc_ms_p95": pct(proc, 95),
        "paint_ms_p50": pct(paints, 50), "paint_ms_p95": pct(paints, 95),
        "e2e_ms_p50": pct(e2e, 50), "e2e_ms_p95": pct(e2e, 95),
        "video_behind_audio_clock_ms_p50": pct(off, 50), "video_behind_audio_clock_ms_p95": pct(off, 95),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="out/app_screens")
    ap.add_argument("--display", choices=["raster", "gl"])
    ap.add_argument("--size", default="1280x760")
    ap.add_argument("--no-measure", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    w = MainWindow(enable_audio=True, display=args.display)
    w.resize(*map(int, args.size.split("x")))
    # never take keyboard focus: keys typed elsewhere must not toggle the app mid-measurement
    w.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    w.setWindowFlag(Qt.WindowType.WindowDoesNotAcceptFocus)
    w.show()
    e = w.engine
    pump(app, 30, e.pipeline_ready.is_set)
    pump(app, 1.5)
    w.grab().save(os.path.join(args.out, "01_start.png"))

    assert w.open_path(args.video)
    w.set_muted(True)
    pump(app, 10, lambda: e.current is not None)
    pump(app, 0.5)
    w.grab().save(os.path.join(args.out, "02_paused_processed.png"))
    w.set_view(View.SIDE_BY_SIDE)
    e.seek(2.0, playing=True)
    pump(app, 1.2)
    w._show_bar()
    pump(app, 0.4)
    w.grab().save(os.path.join(args.out, "03_playing_side_by_side.png"))
    w.set_view(View.PROCESSED)
    w.set_diagnostics(True)
    pump(app, 2.2)
    w._show_bar()
    pump(app, 0.3)
    w.grab().save(os.path.join(args.out, "04_diagnostics.png"))
    e.pause()
    w.set_diagnostics(False)
    w.set_cleanfeed(False)
    pump(app, 1.0)
    w.grab().save(os.path.join(args.out, "05_cleanfeed_off.png"))
    w.set_cleanfeed(True)

    results = []
    if not args.no_measure:
        w.toast.hide()
        for view, mode in ((View.PROCESSED, Quality.QUALITY), (View.SIDE_BY_SIDE, Quality.QUALITY),
                           (View.PROCESSED, Quality.PERFORMANCE)):
            results.append(measure(app, w, view, mode))
            print(json.dumps(results[-1]), flush=True)
    w.close()
    with open(os.path.join(args.out, "measurements.json"), "w") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
