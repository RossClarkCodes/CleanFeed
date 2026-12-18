"""Video display widgets and the overlays painted on top of the picture.

Two interchangeable backends, measured on this laptop (1080p frame into a 1600x900 window, 1.25 DPR):
QPainter.drawImage on a raster widget with smooth scaling, p50 4.3 ms/frame, versus a QOpenGLWidget
texture upload + blit, p50 5.2 ms/frame. Raster wins, so it is the default; ``CLEANFEED_DISPLAY=gl``
or ``--display gl`` selects the GL path, and ``python -m cleanfeed.app --bench-display`` re-measures.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .compose import sbs_layout
from .modes import View
from .scheduler import Frame, RollingWindow

FMT = {"RGB": QImage.Format.Format_RGB888, "BGR": QImage.Format.Format_BGR888}
BUDGET_MS = 1000 / 60
STAGES = ("shot", "geometry", "foreground", "board_model", "upload", "composite", "download")


def fit_rect(w: int, h: int, iw: int, ih: int) -> QRect:
    s = min(w / iw, h / ih)
    fw, fh = round(iw * s), round(ih * s)
    return QRect((w - fw) // 2, (h - fh) // 2, fw, fh)


def mono_font(px: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont("Cascadia Mono")
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPixelSize(px)
    f.setWeight(weight)
    return f


def ui_font(px: int, weight: QFont.Weight = QFont.Weight.Normal, spacing: float = 0.0) -> QFont:
    f = QFont("Segoe UI Variable Text")
    f.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", "Arial"])
    f.setPixelSize(px)
    f.setWeight(weight)
    if spacing:
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return f


class OverlayState:
    """Everything the overlays need besides the frame; the window keeps it up to date."""

    def __init__(self) -> None:
        self.diagnostics = False
        self.peek = False
        self.stats = None            # engine.Stats
        self.system: dict = {}       # SystemMonitor snapshot
        self.info: dict = {}         # device, path, pipeline, mode...
        self.cut_flash_until = 0.0


class _VideoSurface:
    """Shared logic for both backends: frame bookkeeping, paint timing and overlays."""

    presented_cb: Callable[[Frame, float], None] | None

    def _init_surface(self) -> None:
        self.frame: Frame | None = None
        self.image: QImage | None = None
        self.overlay = OverlayState()
        self.presented_cb = None
        self.paint_ms = RollingWindow(2.0)
        self._edit_overlay: QImage | None = None
        self._edit_key = None
        self._curve_key = None
        self._curves: list = []
        self._holding = False
        self._hold_timer = None

    # click-and-hold on the picture peeks at the original
    def _press(self, e) -> None:
        from PySide6.QtCore import QTimer

        if e.button() != Qt.MouseButton.LeftButton:
            return
        if self._hold_timer is None:
            self._hold_timer = QTimer(self)
            self._hold_timer.setSingleShot(True)
            self._hold_timer.timeout.connect(self._hold_start)
        self._hold_timer.start(220)

    def _hold_start(self) -> None:
        self._holding = True
        self.holdChanged.emit(True)

    def _release(self, e) -> None:
        if self._hold_timer is not None:
            self._hold_timer.stop()
        if self._holding:
            self._holding = False
            self.holdChanged.emit(False)

    def set_frame(self, frame: Frame | None) -> None:
        self.frame = frame
        if frame is None or frame.image is None:
            self.image = None
        else:
            img = frame.image
            self.image = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], FMT[frame.fmt])
            if frame.result is not None and frame.result.shot_cut:
                self.overlay.cut_flash_until = time.perf_counter() + 0.25

    def picture_rect(self) -> QRect:
        if self.image is None:
            return QRect()
        return fit_rect(self.width(), self.height(), self.image.width(), self.image.height())

    def _report_presented(self, t_paint0: float) -> None:
        now = time.perf_counter()
        self.paint_ms.add(now, (now - t_paint0) * 1e3)
        f = self.frame
        if f is not None and self.presented_cb is not None and not f.meta.get("presented"):
            self.presented_cb(f, now)

    # ---------------------------------------------------------------------------- overlays
    def paint_overlays(self, p: QPainter) -> None:
        if self.frame is None or self.image is None:
            return
        r = self.picture_rect()
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.frame.content == View.SIDE_BY_SIDE:
            self._paint_sbs_labels(p, r)
        if self.overlay.peek or (self.frame.content == View.ORIGINAL and self.overlay.info.get("cleanfeed_on")
                                 and self.overlay.info.get("view") != View.ORIGINAL):
            self._tag(p, r.left() + 16, r.top() + 16, "ORIGINAL")
        if self.overlay.diagnostics:
            self._paint_diagnostics(p, r)

    def _tag(self, p: QPainter, x: int, y: int, text: str) -> None:
        p.setFont(ui_font(11, QFont.Weight.DemiBold, 1.6))
        fm = p.fontMetrics()
        box = QRectF(x, y, fm.horizontalAdvance(text) + 18, fm.height() + 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(box, 4, 4)
        p.setPen(QColor(235, 235, 235))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_sbs_labels(self, p: QPainter, r: QRect) -> None:
        ih, iw = self.image.height(), self.image.width()
        hw, hh, y, rx = sbs_layout(iw, ih)
        k = r.width() / iw
        right = {"on": "CLEANFEED", "bypass": "CLEANFEED  ·  PASSING THROUGH", "off": "CLEANFEED OFF"}
        p.setFont(ui_font(max(10, round(12 * min(1.4, k * 1.6))), QFont.Weight.DemiBold, 2.0))
        top = r.top() + y * k
        for text, x0, alpha in (("ORIGINAL", 0, 150), (right.get(self.frame.meta.get("right"), "CLEANFEED"), rx, 235)):
            p.setPen(QColor(255, 255, 255, alpha))
            p.drawText(QPointF(r.left() + x0 * k + 14, top - 12), text)

    def _processed_mapping(self, r: QRect) -> tuple[float, float, float]:
        """(ox, oy, scale): full-res frame coords -> widget coords for the processed picture."""
        iw, ih = self.image.width(), self.image.height()
        k = r.width() / iw
        if self.frame.content == View.SIDE_BY_SIDE:
            hw, hh, y, rx = sbs_layout(iw, ih)
            return r.left() + rx * k, r.top() + y * k, k * hw / iw
        return r.left(), r.top(), k

    def _paint_diagnostics(self, p: QPainter, r: QRect) -> None:
        res = self.frame.result
        ox, oy, s = self._processed_mapping(r)
        if res is not None and res.debug.get("geometry") is not None:
            g = res.debug["geometry"]
            self._paint_edit_mask(p, res, ox, oy, s)
            keep = res.debug.get("keep_cols")
            if keep is not None:
                self._paint_keep_cols(p, g, np.asarray(keep, bool), ox, oy, s)
            key = (id(res), ox, oy, s)
            if self._curve_key != key:              # build once per frame, not once per paint
                step = max(1, g.width // 120)
                xs = ox + (np.arange(g.x0, g.x1, step) + 0.5) * s
                self._curves = [QPolygonF([QPointF(x, y) for x, y in zip(xs.tolist(), (oy + c[::step] * s).tolist(),
                                                                         strict=True)])
                                for c in (g.board_top, g.kick_top, g.kick_bottom)]
                self._curve_key = key
            p.setBrush(Qt.BrushStyle.NoBrush)
            for poly, pen in zip(self._curves, (QPen(QColor(255, 255, 255, 230), 1.4), QPen(QColor(255, 255, 255, 230), 1.4),
                                                QPen(QColor(160, 160, 160, 200), 1.0, Qt.PenStyle.DashLine)), strict=True):
                p.setPen(pen)
                p.drawPolyline(poly)
        if time.perf_counter() < self.overlay.cut_flash_until:
            p.setPen(QPen(QColor(255, 255, 255, 220), 6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(r.adjusted(3, 3, -3, -3))
            self._tag(p, r.left() + 16, r.bottom() - 40, "SHOT CUT")
        self._paint_panel(p)

    def _paint_edit_mask(self, p: QPainter, res, ox: float, oy: float, s: float) -> None:
        rgba = self.frame.meta.get("edit_rgba")      # built off the GUI thread by the engine
        if rgba is None or res.board_mask is None:
            return
        if self._edit_key is not rgba:
            self._edit_overlay = QImage(rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0],
                                        QImage.Format.Format_RGBA8888_Premultiplied)
            self._edit_key = rgba
        h, w = res.board_mask.shape
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        p.drawImage(QRectF(ox, oy, w * s, h * s), self._edit_overlay)

    def _paint_keep_cols(self, p: QPainter, g, keep: np.ndarray, ox: float, oy: float, s: float) -> None:
        band = keep[g.x0:g.x1]
        if not band.any():
            return
        d = np.diff(np.concatenate([[0], band.astype(np.int8), [0]]))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 110))
        for a, b in zip(starts, ends, strict=True):
            top, bot = float(g.board_top[a:b].min()), float(g.kick_top[a:b].max())
            p.drawRect(QRectF(ox + (g.x0 + a) * s, oy + top * s, (b - a) * s, (bot - top) * s))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 120), 1, Qt.PenStyle.DotLine))
        for a, b in zip(starts, ends, strict=True):
            top, bot = float(g.board_top[a:b].min()), float(g.kick_top[a:b].max())
            p.drawRect(QRectF(ox + (g.x0 + a) * s, oy + top * s, (b - a) * s, (bot - top) * s))

    def _paint_panel(self, p: QPainter) -> None:
        st, info, sysm = self.overlay.stats, self.overlay.info, self.overlay.system
        res = self.frame.result if self.frame else None
        now = time.perf_counter()
        paint = self.paint_ms.percentile(now, 50)

        def fmt(v, unit="", nd=1):
            return "–" if v is None else f"{v:.{nd}f}{unit}"

        rows: list[tuple[str, str]] = [
            ("device", info.get("device", "?")),
            ("decode", info.get("path", "?")),
            ("display", f"{info.get('backend', '?')}  {fmt(paint, ' ms')}"),
            ("mode", info.get("mode", "?")),
        ]
        if st is not None:
            rows += [
                ("process", f"{st.proc_fps:4.1f} fps   p50 {fmt(st.proc_ms_p50, ' ms')}"),
                ("display", f"{st.display_fps:4.1f} fps   e2e {fmt(st.e2e_ms_p50, ' ms', 0)}"),
                ("a/v", f"video {fmt(st.av_offset_ms_p50, ' ms')} behind audio clock"),
                ("dropped", f"{st.dropped_total} total   {st.dropped_recent} in 2 s"),
            ]
        if res is not None:
            rows.append(("board", f"conf {res.confidence:.2f}   {'editing' if res.edited else 'passthrough'}"))
        else:
            rows.append(("board", "not processed"))
        gpu = sysm.get("gpu")
        rows.append(("gpu", f"{gpu['util']:.0f}%   {gpu['mem_used']:.0f}/{gpu['mem_total']:.0f} MiB" if gpu else "n/a"))
        if sysm.get("torch_mb") is not None:
            rows.append(("torch", f"{sysm['torch_mb']:.0f} MiB allocated"))
        if sysm.get("cpu_proc") is not None:
            rows.append(("cpu", f"app {sysm['cpu_proc']:.0f}%   system {sysm.get('cpu_sys', 0):.0f}%"))

        stages = [(k, (st.stage_ms if st else {}).get(k)) for k in STAGES]
        stages = [(k, v) for k, v in stages if v is not None]
        total = (st.stage_ms if st else {}).get("total")
        lh, pad, w = 17, 14, 300
        h = pad * 2 + 22 + len(rows) * lh + 14 + (len(stages) + 1) * 15 + 8
        x, y = self.width() - w - 16, 16
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(8, 8, 8, 215))
        p.drawRoundedRect(QRectF(x, y, w, h), 8, 8)
        p.setFont(ui_font(10, QFont.Weight.DemiBold, 2.0))
        p.setPen(QColor(150, 150, 150))
        p.drawText(QPointF(x + pad, y + pad + 10), "DIAGNOSTICS")
        p.setFont(mono_font(11))
        cy = y + pad + 22
        for k, v in rows:
            cy += lh
            p.setPen(QColor(130, 130, 130))
            p.drawText(QPointF(x + pad, cy), k)
            p.setPen(QColor(230, 230, 230))
            p.drawText(QPointF(x + pad + 64, cy), v)
        cy += 14
        bx, bw = x + pad + 92, w - pad * 2 - 92 - 44
        scale = bw / BUDGET_MS
        for k, v in [*stages, ("total", total)]:
            if v is None:
                continue
            cy += 15
            p.setPen(QColor(130, 130, 130))
            p.drawText(QPointF(x + pad, cy), k)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 60))
            p.drawRect(QRectF(bx, cy - 8, bw, 7))
            p.setBrush(QColor(240, 240, 240) if k != "total" else QColor(255, 255, 255))
            p.drawRect(QRectF(bx, cy - 8, min(bw, v * scale), 7))
            p.setPen(QColor(200, 200, 200))
            p.drawText(QPointF(bx + bw + 6, cy), f"{v:4.1f}")
        p.setPen(QPen(QColor(255, 255, 255, 140), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(bx + bw, y + h - (len(stages) + 1) * 15 - 14), QPointF(bx + bw, cy + 2))


class RasterVideoView(QWidget, _VideoSurface):
    backend = "raster"
    doubleClicked = Signal()
    holdChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._init_surface()
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setMouseTracking(True)
        self.setAutoFillBackground(False)

    def paintEvent(self, event) -> None:  # noqa: N802
        t0 = time.perf_counter()
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        if self.image is not None:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(self.picture_rect(), self.image)
            self.paint_overlays(p)
        p.end()
        self._report_presented(t0)

    def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
        self.doubleClicked.emit()

    def mousePressEvent(self, e) -> None:  # noqa: N802
        self._press(e)

    def mouseReleaseEvent(self, e) -> None:  # noqa: N802
        self._release(e)


def make_gl_view(parent: QWidget | None = None):
    """QOpenGLWidget backend: glTexSubImage2D into a persistent texture, drawn with a blitter."""
    from PySide6.QtOpenGL import QOpenGLTexture, QOpenGLTextureBlitter
    from PySide6.QtOpenGLWidgets import QOpenGLWidget

    gl_fmt = {"RGB": 0x1907, "BGR": 0x80E0}   # GL_RGB, GL_BGR

    class GLVideoView(QOpenGLWidget, _VideoSurface):
        backend = "opengl"
        doubleClicked = Signal()
        holdChanged = Signal(bool)

        def __init__(self, parent=None):
            super().__init__(parent)
            self._init_surface()
            self.setMouseTracking(True)
            self.tex = None

        def initializeGL(self) -> None:  # noqa: N802
            self.gl = self.context().functions()
            self.blitter = QOpenGLTextureBlitter()
            self.blitter.create()

        def _ensure_texture(self, w: int, h: int) -> None:
            if self.tex is not None and (self.tex.width(), self.tex.height()) == (w, h):
                return
            if self.tex is not None:
                self.tex.destroy()
            self.tex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            self.tex.setSize(w, h)
            self.tex.setFormat(QOpenGLTexture.TextureFormat.RGB8_UNorm)
            self.tex.allocateStorage()
            self.tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)

        def paintGL(self) -> None:  # noqa: N802
            t0 = time.perf_counter()
            p = QPainter(self)
            p.beginNativePainting()
            gl = self.gl
            gl.glClearColor(0, 0, 0, 1)
            gl.glClear(0x4000)
            f = self.frame
            if f is not None and f.image is not None:
                img = np.ascontiguousarray(f.image)
                h, w = img.shape[:2]
                self._ensure_texture(w, h)
                self.tex.bind()
                gl.glPixelStorei(0x0CF5, 1)
                gl.glTexSubImage2D(0x0DE1, 0, 0, 0, w, h, gl_fmt[f.fmt], 0x1401, img.data)
                dpr = self.devicePixelRatioF()
                vp = QRect(0, 0, round(self.width() * dpr), round(self.height() * dpr))
                target = fit_rect(vp.width(), vp.height(), w, h)
                self.blitter.bind()
                self.blitter.blit(self.tex.textureId(), QOpenGLTextureBlitter.targetTransform(target, vp),
                                  QOpenGLTextureBlitter.Origin.OriginTopLeft)
                self.blitter.release()
                self.tex.release()
            p.endNativePainting()
            if f is not None and f.image is not None:
                self.paint_overlays(p)
            p.end()
            self._report_presented(t0)

        def mouseDoubleClickEvent(self, e) -> None:  # noqa: N802
            self.doubleClicked.emit()

        def mousePressEvent(self, e) -> None:  # noqa: N802
            self._press(e)

        def mouseReleaseEvent(self, e) -> None:  # noqa: N802
            self._release(e)

    return GLVideoView(parent)


def make_view(backend: str = "raster", parent: QWidget | None = None):
    if backend in ("gl", "opengl"):
        try:
            return make_gl_view(parent)
        except Exception:
            pass
    return RasterVideoView(parent)


def bench_display(frames: int = 120, size: tuple[int, int] = (1600, 900)) -> dict[str, float]:
    """Paint cost (ms p50) of a 1080p frame on each backend, measured with real windows."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(0)
    imgs = [rng.integers(0, 255, (1080, 1920, 3), np.uint8) for _ in range(4)]
    out = {}
    for backend in ("raster", "gl"):
        v = make_view(backend)
        v.resize(*size)
        v.show()
        for _ in range(10):
            app.processEvents()
        ts = []
        for i in range(frames):
            v.set_frame(Frame(i, i / 60, image=imgs[i % 4], fmt="BGR", content=View.PROCESSED))
            t = time.perf_counter()
            v.repaint()
            app.processEvents()
            ts.append((time.perf_counter() - t) * 1e3)
        out[v.backend] = float(np.median(ts[10:]))
        v.close()
    return out
