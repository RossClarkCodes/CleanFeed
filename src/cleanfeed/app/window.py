"""CleanFeed main window: start screen, video surface, auto-hiding control bar, diagnostics, export."""

from __future__ import annotations

import os
import sys
import threading
import time

from PySide6.QtCore import QEasingCurve, QEvent, QPointF, QPropertyAnimation, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QIcon,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from ..profiles import recording_directory
from . import style
from .engine import PlaybackEngine
from .export import ExportJob
from .modes import Quality, View, pipeline_settings
from .sources import SourceError, list_capture_devices, source_options
from .sysmon import SystemMonitor
from .view import make_view, ui_font

VIDEO_FILTER = "Video files (*.mp4 *.mov *.mkv *.m4v *.avi *.ts *.mts *.webm);;All files (*)"
HIDE_AFTER_S = 2.5
ICE_DISCOVERY = "Find on-ice ads (experimental)"
ICE_HINT = "For videos without a registered profile. Repeated logos are learned in memory for this video only."


def fmt_time(t: float) -> str:
    t = max(0, int(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def app_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(12, 12, 12))
    p.setPen(QPen(QColor(235, 235, 235), 3))
    p.drawRoundedRect(QRectF(4, 4, 56, 56), 14, 14)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(245, 245, 245))
    p.drawRoundedRect(QRectF(14, 27, 36, 10), 2, 2)
    p.end()
    return QIcon(pm)


# ------------------------------------------------------------------------------------- small widgets
class PlayButton(QPushButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.playing = False
        self.setFixedSize(34, 34)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip("Play / pause  (Space)")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_playing(self, playing: bool) -> None:
        if playing != self.playing:
            self.playing = playing
            self.update()

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(240, 240, 240))
        cx, cy = self.width() / 2, self.height() / 2
        if self.playing:
            for dx in (-5, 2):
                p.drawRoundedRect(QRectF(cx + dx, cy - 7, 3.4, 14), 1, 1)
        else:
            path = QPainterPath(QPointF(cx - 4.5, cy - 7.5))
            path.lineTo(QPointF(cx + 7.5, cy))
            path.lineTo(QPointF(cx - 4.5, cy + 7.5))
            path.closeSubpath()
            p.drawPath(path)
        p.end()


class CleanFeedToggle(QPushButton):
    """'CleanFeed' with a small dot: a pale green dot when on (the app's only colour), a grey ring when off."""

    def __init__(self, parent=None):
        super().__init__("CleanFeed", parent)
        self.setCheckable(True)
        self.setChecked(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip("CleanFeed on / off  (C)")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet("QPushButton { padding-left: 24px; }")

    def paintEvent(self, e) -> None:  # noqa: N802
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QPointF(13, self.height() / 2)
        if self.isChecked():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(style.ON_DOT))
            p.drawEllipse(c, 3.5, 3.5)
        else:
            p.setPen(QPen(QColor(120, 120, 120), 1.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, 3.2, 3.2)
        p.end()


class SeekSlider(QSlider):
    """Jumps to the clicked position; emits ``seekRequested`` (throttled while dragging)."""

    seekRequested = Signal(float)   # fraction 0..1

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(0, 10000)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._last_emit = 0.0
        self.sliderMoved.connect(self._moved)
        self.sliderReleased.connect(lambda: self.seekRequested.emit(self.value() / self.maximum()))

    def mousePressEvent(self, e) -> None:  # noqa: N802
        if e.button() == Qt.MouseButton.LeftButton:
            v = QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), int(e.position().x()), self.width())
            self.setValue(v)
            self.seekRequested.emit(v / self.maximum())
        super().mousePressEvent(e)

    def _moved(self, v: int) -> None:
        now = time.perf_counter()
        if now - self._last_emit > 0.15:
            self._last_emit = now
            self.seekRequested.emit(v / self.maximum())


class ControlBar(QWidget):
    def paintEvent(self, e) -> None:  # noqa: N802
        p = QPainter(self)
        g = QLinearGradient(0, 0, 0, self.height())
        g.setColorAt(0.0, QColor(0, 0, 0, 0))
        g.setColorAt(0.35, QColor(0, 0, 0, 150))
        g.setColorAt(1.0, QColor(0, 0, 0, 215))
        p.fillRect(self.rect(), g)
        p.end()


class StartPanel(QWidget):
    """Empty state: wordmark, tagline, source selector, open button."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("startPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"#startPanel {{ background: {style.BG}; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 40, 40, 28)
        lay.addStretch(5)
        mark = QLabel("CleanFeed")
        mark.setFont(ui_font(64, QFont.Weight.Light, -1.0))
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setStyleSheet("color: #f2f2f2; background: transparent;")
        tag = QLabel("All the game. None of the noise.")
        tag.setFont(ui_font(17, QFont.Weight.Normal, 0.4))
        tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tag.setStyleSheet(f"color: {style.MUTED}; background: transparent;")
        lay.addWidget(mark)
        lay.addSpacing(6)
        lay.addWidget(tag)
        lay.addSpacing(44)

        self.prepare_button = QPushButton("Prepare and play")
        self.prepare_button.setObjectName("primary")
        self.prepare_button.setToolTip("Clean a recording, save it as an MP4 and play it when ready")
        self.open_button = QPushButton("Preview cleanup")
        self.open_button.setToolTip("Open a recording with live cleanup controls")
        self.render_button = QPushButton("Play an export")
        self.render_button.setToolTip("Watch an already cleaned file at its recorded frame rate")
        for button in (self.prepare_button, self.open_button, self.render_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.prepare_button)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addSpacing(14)
        hint = QLabel("Save a cleaned copy first for smooth playback.")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet(f"color: {style.MUTED}; font-size: 13px; background: transparent;")
        lay.addWidget(hint)
        lay.addSpacing(22)
        options = QHBoxLayout()
        options.addStretch(1)
        options.addWidget(self.open_button)
        options.addSpacing(16)
        options.addWidget(self.render_button)
        options.addStretch(1)
        lay.addLayout(options)

        srow = QHBoxLayout()
        srow.addStretch(1)
        slabel = QLabel("Source")
        slabel.setStyleSheet(f"color: {style.FAINT}; font-size: 12px; background: transparent;")
        self.source_combo = QComboBox()
        self.source_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.source_combo.setMinimumWidth(240)
        srow.addWidget(slabel)
        srow.addSpacing(8)
        srow.addWidget(self.source_combo)
        srow.addStretch(1)
        lay.addLayout(srow)
        lay.addStretch(6)

        self.status = QLabel("Starting engine…")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status.setStyleSheet(f"color: {style.FAINT}; font-size: 11px; background: transparent;")
        lay.addWidget(self.status)
        self.set_sources(source_options([]))

    def set_sources(self, options) -> None:
        self.source_combo.clear()
        model: QStandardItemModel = self.source_combo.model()
        for opt in options:
            label = f"{opt.label}  —  {opt.note}" if opt.note else opt.label
            self.source_combo.addItem(label, opt.kind)
            item = model.item(self.source_combo.count() - 1)
            if not opt.available:
                item.setEnabled(False)
        self.source_combo.setCurrentIndex(0)


class Toast(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: rgba(10,10,10,0.82); color: #ececec; border-radius: 15px;"
                           " padding: 7px 16px; font-size: 12px;")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_text(self, text: str, ms: int = 1600) -> None:
        self.setText(text)
        self.adjustSize()
        par = self.parentWidget()
        self.move((par.width() - self.width()) // 2, 28)
        self.show()
        self.raise_()
        self._timer.start(ms)


class ExportDialog(QDialog):
    def __init__(self, parent, src_path: str, mode: Quality, auto_ice: bool = False, *, prepare: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Prepare and play" if prepare else "Export")
        self.preparing = prepare
        self.setModal(True)
        self.setMinimumWidth(520)
        self.src_path, self.mode = src_path, mode
        self.job: ExportJob | None = None
        self._close_after_cancel = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(12)
        title = QLabel("Save a clean copy" if prepare else "Export processed video")
        title.setFont(ui_font(17, QFont.Weight.Normal))
        lay.addWidget(title)
        sub = QLabel(f"{os.path.basename(src_path)}  ·  {mode.value} mode")
        sub.setTextFormat(Qt.TextFormat.PlainText)
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {style.MUTED}; font-size: 12px;")
        lay.addWidget(sub)
        row = QHBoxLayout()
        stem, _ = os.path.splitext(src_path)
        self.path_edit = QLineEdit(stem + "_cleanfeed.mp4")
        self.browse = QPushButton("Choose…")
        self.browse.clicked.connect(self._browse)
        row.addWidget(self.path_edit, 1)
        row.addWidget(self.browse)
        lay.addLayout(row)
        self.sbs = QCheckBox("Side-by-side  (original | CleanFeed)")
        self.sbs.toggled.connect(self._sbs_toggled)
        lay.addWidget(self.sbs)
        self.auto_ice = QCheckBox(ICE_DISCOVERY)
        self.auto_ice.setToolTip(ICE_HINT)
        self.auto_ice.setChecked(auto_ice)
        from ..profiles import load_registered

        profile = load_registered(src_path)
        self.references = tuple(t.image for t in profile.targets) if profile else None
        self.chosen = None
        self.ice_summary = QLabel()
        self.review_btn = QPushButton("Review ice ads")
        self.review_btn.setStyleSheet(f"border: 1px solid {style.FAINT};")
        self.review_btn.clicked.connect(self._review_ice)
        self.reset_ice = QPushButton("Reset")
        self.reset_ice.clicked.connect(self._reset_ice)
        options = QHBoxLayout()
        options.addWidget(self.auto_ice)
        options.addWidget(self.ice_summary)
        options.addStretch()
        options.addWidget(self.reset_ice)
        options.addWidget(self.review_btn)
        lay.addLayout(options)
        self._update_ice()
        self.autoplay = QCheckBox("Play the saved video when ready")
        self.autoplay.setChecked(prepare)
        lay.addWidget(self.autoplay)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setValue(0)
        lay.addSpacing(4)
        lay.addWidget(self.progress)
        self.status = QLabel(" ")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setStyleSheet(f"color: {style.MUTED}; font-size: 12px;")
        lay.addWidget(self.status)
        btns = QHBoxLayout()
        btns.addStretch(1)
        self.cancel_btn = QPushButton("Close")
        self.cancel_btn.clicked.connect(self._cancel_or_close)
        self.start_btn = QPushButton("Prepare" if prepare else "Export")
        self.start_btn.setStyleSheet("QPushButton { border: 1px solid rgba(255,255,255,0.7); padding: 6px 20px; }")
        self.start_btn.clicked.connect(self.start)
        self.watch_btn = QPushButton("Play export")
        self.watch_btn.clicked.connect(self._watch)
        self.watch_btn.hide()
        btns.addWidget(self.watch_btn)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.start_btn)
        lay.addLayout(btns)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)

    def _review_ice(self):
        from .ice_review import IceReview

        review = IceReview(self, self.src_path, self.references, self.chosen)
        if review.exec() == QDialog.DialogCode.Accepted:
            self.references = review.samples
            self.chosen = review.chosen
            self._update_ice()
        review.deleteLater()

    def _reset_ice(self):
        from ..profiles import load_registered

        profile = load_registered(self.src_path)
        self.references = tuple(t.image for t in profile.targets) if profile else None
        self.chosen = None
        self._update_ice()

    def _update_ice(self):
        self.auto_ice.setVisible(self.references is None)
        self.ice_summary.setVisible(self.references is not None)
        self.reset_ice.setVisible(self.chosen is not None)
        if self.chosen is not None:
            n = len(self.chosen)
            self.ice_summary.setText(f"Ice tracking  ·  {n} selected" if n else "Ice tracking off")
        elif self.references is not None:
            n = len(self.references)
            self.ice_summary.setText(f"Ice tracking  ·  {n} saved reference{'s' if n != 1 else ''}")

    def _sbs_toggled(self, on: bool) -> None:
        p = self.path_edit.text()
        for a, b in (("_cleanfeed.mp4", "_sbs.mp4"),) if on else (("_sbs.mp4", "_cleanfeed.mp4"),):
            if p.endswith(a):
                self.path_edit.setText(p[: -len(a)] + b)

    def _browse(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export to", self.path_edit.text(), "MP4 video (*.mp4)")
        if path:
            self.path_edit.setText(path)

    def start(self, start: float | None = None, duration: float | None = None) -> None:
        out = self.path_edit.text().strip()
        if not out:
            return
        if self.job is not None and self.job.state == "running":
            return
        if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(self.src_path)):
            self.status.setText("Choose a different file name than the source.")
            return
        if os.path.exists(out):
            try:
                if os.path.samefile(out, self.src_path):
                    self.status.setText("The output points to the source. Choose another file.")
                    return
            except OSError:
                self.status.setText("Unable to check the destination. Choose another file.")
                return
            answer = QMessageBox.question(
                self, "Replace an existing video?",
                f"Replace {os.path.basename(out)} when the export finishes?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.watch_btn.hide()
        self.progress.setValue(0)
        self.browse.setEnabled(False)
        samples = None if self.chosen is None else tuple(self.references[i] for i in self.chosen)
        self.job = ExportJob(self.src_path, out, ice_samples=samples, side_by_side=self.sbs.isChecked(), mode=self.mode,
                             start=start or None, duration=duration or None, auto_ice=self.auto_ice.isChecked())
        self.job.start()
        self.start_btn.setEnabled(False)
        self.sbs.setEnabled(False)
        self.auto_ice.setEnabled(False)
        self.review_btn.setEnabled(False)
        self.reset_ice.setEnabled(False)
        self.path_edit.setEnabled(False)
        self.cancel_btn.setText("Cancel")
        self.status.setText("Starting…")
        self._t0 = time.perf_counter()
        self._timer.start(100)

    def _poll(self) -> None:
        j = self.job
        if j is None:
            return
        self.progress.setValue(int(j.progress * 1000))
        if j.state == "running":
            if not self.cancel_btn.isEnabled():
                return
            if j.done_frames and j.total_frames and j.done_frames >= j.total_frames:
                self.status.setText("Finishing and checking the video…")
                return
            if j.done_frames:
                el = time.perf_counter() - self._t0
                fps = j.done_frames / max(el, 1e-6)
                left = (j.total_frames - j.done_frames) / fps if j.total_frames and fps else 0
                remaining = f"  ·  about {fmt_time(left)} left" if j.total_frames else ""
                self.status.setText(f"{j.done_frames} / {j.total_frames or '?'} frames  ·  {fps:.0f} fps{remaining}")
            return
        self._timer.stop()
        self.status.setText(j.message)
        self.browse.setEnabled(True)
        self.cancel_btn.setEnabled(True)
        self.watch_btn.setVisible(j.state == "done")
        if self._close_after_cancel:
            self.reject()
            return
        self.cancel_btn.setText("Close")
        self.start_btn.setEnabled(True)
        self.sbs.setEnabled(True)
        self.auto_ice.setEnabled(True)
        self.review_btn.setEnabled(True)
        self.reset_ice.setEnabled(True)
        self.path_edit.setEnabled(True)
        if j.state == "done" and self.autoplay.isChecked():
            self._watch()

    def _watch(self) -> None:
        if self.job is None or self.job.state != "done":
            return
        window = self.parent()
        if window.open_render(self.job.out):
            if self.preparing:
                window.set_return_source(self.src_path, 0., self.auto_ice.isChecked())
            self.accept()

    def _cancel_or_close(self) -> None:
        if self.job is not None and self.job.state == "running":
            self.job.cancel()
            self.cancel_btn.setEnabled(False)
            self.status.setText("Cancelling…")
        else:
            self.accept()

    def reject(self) -> None:
        # The window close button and Esc both go through QDialog.reject.
        # Keep the event loop alive until the worker releases its output.
        if self.job is not None and self.job.state == "running":
            self._close_after_cancel = True
            self._cancel_or_close()
            return
        self._timer.stop()
        super().reject()


# ------------------------------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    devicesFound = Signal(list)

    def __init__(self, enable_audio: bool = True, display: str | None = None, list_devices: bool = True,
                 error_handler=None):
        super().__init__()
        self.setWindowTitle("CleanFeed")
        self.setWindowIcon(app_icon())
        self.setStyleSheet(style.QSS)
        self.resize(1280, 760)
        self.setMinimumSize(820, 500)
        self.setAcceptDrops(True)
        self.error_handler = error_handler or self._show_error_dialog

        self.engine = PlaybackEngine(enable_audio=enable_audio)
        self.sysmon = SystemMonitor()
        self.source = None
        self._last_activity = time.perf_counter()
        self._bar_visible = True
        self._seen_pipeline_error: str | None = None
        self._seen_decode_error: str | None = None
        self._opening_at: float | None = None
        self._return_to: tuple[str, float, bool] | None = None
        self._export_dialog: ExportDialog | None = None

        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        self.backend = display or os.environ.get("CLEANFEED_DISPLAY", "raster")
        self.view = make_view(self.backend, central)
        self.view.presented_cb = self.engine.on_presented
        self.view.doubleClicked.connect(self.toggle_fullscreen)
        self.view.holdChanged.connect(self.set_peek)
        self.view.installEventFilter(self)
        self.start_panel = StartPanel(central)
        self.start_panel.open_button.clicked.connect(self.open_dialog)
        self.start_panel.prepare_button.clicked.connect(self.prepare_recording)
        self.start_panel.render_button.clicked.connect(self._render_dialog)
        self.start_panel.source_combo.activated.connect(self._source_chosen)
        self._build_control_bar(central)
        self.toast = Toast(central)
        self._build_menu()
        self.control_bar.hide()

        self.devicesFound.connect(lambda names: self.start_panel.set_sources(source_options(names)))
        if list_devices:
            threading.Thread(target=lambda: self.devicesFound.emit(list_capture_devices()), daemon=True).start()

        self.tick_timer = QTimer(self)
        self.tick_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.tick_timer.timeout.connect(self._tick)
        self.tick_timer.start(2)
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._update_ui)
        self.ui_timer.start(200)

    # ------------------------------------------------------------------------------------- layout
    def _build_control_bar(self, parent: QWidget) -> None:
        bar = ControlBar(parent)
        bar.setObjectName("controlBar")
        bar.setMouseTracking(True)
        v = QVBoxLayout(bar)
        v.setContentsMargins(18, 26, 18, 10)
        v.setSpacing(4)
        self.seek = SeekSlider()
        self.seek.seekRequested.connect(self._seek_fraction)
        v.addWidget(self.seek)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.play_btn = PlayButton()
        self.play_btn.clicked.connect(self.toggle_play)
        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setObjectName("timeLabel")
        self.stats_label = QLabel("")
        self.stats_label.hide()
        self.stats_label.setObjectName("statsLabel")
        self.stats_label.setToolTip("processing fps · processing latency p50 (2 s) · decode-to-display p50 · dropped")
        row.addWidget(self.play_btn)
        row.addSpacing(4)
        row.addWidget(self.time_label)
        row.addSpacing(16)
        row.addWidget(self.stats_label)
        row.addStretch(1)

        self.back_btn = QPushButton("Back to source")
        self.back_btn.clicked.connect(self._back_to_source)
        self.back_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.back_btn.hide()
        row.addWidget(self.back_btn)
        self.cf_toggle = CleanFeedToggle()
        self.cf_toggle.toggled.connect(self.set_cleanfeed)
        row.addWidget(self.cf_toggle)
        row.addSpacing(8)
        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.view_buttons: dict[View, QPushButton] = {}
        for i, (view, label, key) in enumerate(((View.PROCESSED, "Processed", "1"), (View.ORIGINAL, "Original", "2"),
                                                (View.SIDE_BY_SIDE, "Side by side", "3"))):
            b = QPushButton(label)
            b.setObjectName("segment")
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setToolTip(f"{label}  ({key})")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.view_group.addButton(b, i)
            self.view_buttons[view] = b
            row.addWidget(b)
        self.view_buttons[View.PROCESSED].setChecked(True)
        self.view_group.idClicked.connect(lambda i: self.set_view(list(View)[i]))
        row.addSpacing(8)
        self.mode_combo = QComboBox()
        self.mode_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for q in Quality:
            self.mode_combo.addItem(q.value, q)
        self.mode_combo.setFixedWidth(128)
        self.mode_combo.setToolTip("Quality: detection at 640 px. Performance: 480 px.")
        self.mode_combo.currentIndexChanged.connect(lambda i: self.set_mode(Quality(self.mode_combo.itemData(i))))
        row.addWidget(self.mode_combo)
        self.export_btn = QPushButton("Export")
        self.export_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.export_btn.setToolTip("Export processed video  (Ctrl+E)")
        self.export_btn.clicked.connect(self.export_dialog)
        row.addWidget(self.export_btn)
        self.more_btn = QPushButton("···")
        self.more_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.more_btn.setFixedWidth(40)
        self.more_btn.setToolTip("More")
        row.addWidget(self.more_btn)
        v.addLayout(row)
        for w in bar.findChildren(QWidget):
            w.setMouseTracking(True)
        self.control_bar = bar
        self._bar_fx = QGraphicsOpacityEffect(bar)
        self._bar_fx.setOpacity(1.0)
        self._bar_anim = QPropertyAnimation(self._bar_fx, b"opacity", self)
        self._bar_anim.setDuration(220)
        self._bar_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._bar_anim.finished.connect(self._bar_anim_done)

    def _build_menu(self) -> None:
        m = QMenu(self)
        def act(text, slot, shortcut=None, checkable=False):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
                a.setShortcutVisibleInContextMenu(True)
            a.setCheckable(checkable)
            a.triggered.connect(slot)
            m.addAction(a)
            self.addAction(a)
            return a
        act("Open video…", self.open_dialog, "Ctrl+O")
        act("Play an exported video…", self._render_dialog, "Ctrl+Shift+O")
        self.export_action = act("Export…", self.export_dialog, "Ctrl+E")
        m.addSeparator()
        self.auto_ice_action = act(ICE_DISCOVERY, self.set_auto_ice, checkable=True)
        self.auto_ice_action.setToolTip(ICE_HINT)
        self.diag_action = act("Developer diagnostics", lambda on: self.set_diagnostics(on), "D", True)
        self.mute_action = act("Mute", lambda on: self.set_muted(on), "M", True)
        act("Fullscreen", self.toggle_fullscreen, "F")
        m.addSeparator()
        act("Keyboard shortcuts", self.show_shortcuts, "?")
        self.more_menu = m
        self.more_btn.setMenu(m)
        self.more_btn.setStyleSheet("QPushButton::menu-indicator { image: none; width: 0; }")

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        self._layout_children()

    def _layout_children(self) -> None:
        c = self.centralWidget()
        w, h = c.width(), c.height()
        self.view.setGeometry(0, 0, w, h)
        self.start_panel.setGeometry(0, 0, w, h)
        bh = 96
        self.control_bar.setGeometry(0, h - bh, w, bh)
        self.control_bar.raise_()
        if self.toast.isVisible():
            self.toast.move((w - self.toast.width()) // 2, 28)

    # ------------------------------------------------------------------------------------- opening
    def open_dialog(self) -> None:
        start_dir = os.path.dirname(self.source.path) if self.source else recording_directory()
        path, _ = QFileDialog.getOpenFileName(self, "Open video", start_dir, VIDEO_FILTER)
        if path:
            self.open_path(path)

    def prepare_recording(self) -> None:
        """Render the recording without running a concurrent preview in the background."""
        from .sources import FileSource

        path, _ = QFileDialog.getOpenFileName(self, "Prepare a recording", recording_directory(), VIDEO_FILTER)
        if not path:
            return
        try:
            FileSource(path)
        except SourceError as exc:
            self.error_handler("Can't open this video", str(exc))
            return
        self._export_dialog = ExportDialog(self, path, Quality.QUALITY, prepare=True)
        self._export_dialog.open()

    def _render_dialog(self) -> None:
        root = os.path.dirname(self.source.path) if self.source else recording_directory()
        path, _ = QFileDialog.getOpenFileName(self, "Play an exported video", root, VIDEO_FILTER)
        if path:
            self.open_render(path)

    def open_render(self, path: str) -> bool:
        """Watch a finished file at the source clock rate, without another cleanup pass."""
        e = self.engine
        previous = self._return_to
        if self.source is not None and not e.rendered:
            previous = self.source.path, e.display_position(), e.auto_ice
        if not self.open_path(path, rendered=True):
            return False
        self._return_to = previous
        self.back_btn.setVisible(previous is not None)
        e.play()
        return True

    def set_return_source(self, path: str, position: float, auto_ice: bool) -> None:
        self._return_to = path, position, auto_ice
        self.back_btn.show()

    def _back_to_source(self) -> None:
        if self._return_to:
            path, position, auto_ice = self._return_to
            if self.open_path(path):
                self.engine.auto_ice = auto_ice
                self.auto_ice_action.setChecked(auto_ice)
                self.engine.seek(position, playing=False)

    def open_path(self, path: str, *, rendered: bool = False) -> bool:
        try:
            self.source = self.engine.open(path, rendered=rendered)
        except SourceError as e:
            self.error_handler("Can't open this video", str(e))
            return False
        except Exception as e:  # never crash on a bad file
            self.error_handler("Can't open this video", f"{os.path.basename(path)}\n\n{e.__class__.__name__}: {e}")
            return False
        self.setWindowTitle(f"CleanFeed  —  {self.source.label}")
        self._seen_decode_error = None
        self._return_to = None
        self.back_btn.hide()
        self.engine.peek = self.view.overlay.peek = False
        self.view.overlay.info = self._info()
        for widget in (self.cf_toggle, *self.view_buttons.values(), self.mode_combo, self.export_btn):
            widget.setVisible(not rendered)
        self.export_action.setEnabled(not rendered)
        self.auto_ice_action.setEnabled(not rendered)
        self.auto_ice_action.setChecked(self.engine.auto_ice)
        self.start_panel.hide()
        self.control_bar.show()
        self._show_bar()
        self.view.set_frame(None)
        self.view.update()
        self._opening_at = time.perf_counter()
        self.toast.hide()
        return True

    def _source_chosen(self, idx: int) -> None:
        if self.start_panel.source_combo.itemData(idx) == "file":
            self.open_dialog()

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:  # noqa: N802
        for u in e.mimeData().urls():
            if u.isLocalFile():
                self.open_path(u.toLocalFile())
                break

    def _show_error_dialog(self, title: str, text: str) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("CleanFeed")
        box.setIcon(QMessageBox.Icon.NoIcon)
        box.setText(f"<span style='font-size:15px'>{title}</span>")
        box.setInformativeText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Ok)
        box.open()

    # ------------------------------------------------------------------------------------- actions
    def toggle_play(self) -> None:
        if self.source is None:
            self.open_dialog()
            return
        self.engine.toggle_play()
        self.play_btn.set_playing(self.engine.playing)
        self._show_bar()

    def _seek_fraction(self, frac: float) -> None:
        if self.source is not None and self.engine.duration:
            self.engine.seek(frac * self.engine.duration)

    def seek_relative(self, dt: float) -> None:
        if self.source is not None:
            base = self.engine.display_position()
            self.engine.seek(base + dt)
            self._show_bar()

    def _refresh_if_paused(self) -> None:
        if self.source is not None and not self.engine.playing:
            self.engine.refresh()

    def set_cleanfeed(self, on: bool) -> None:
        if self.engine.rendered or self.engine.cleanfeed_on == on or (on and self.engine.device == "unavailable"):
            return
        self.engine.cleanfeed_on = on
        self.cf_toggle.blockSignals(True)
        self.cf_toggle.setChecked(on)
        self.cf_toggle.blockSignals(False)
        self.toast.show_text("CleanFeed on" if on else "CleanFeed off  ·  original broadcast")
        self._refresh_if_paused()

    def set_view(self, view: View) -> None:
        if self.engine.rendered:
            return
        self.view_buttons[view].setChecked(True)
        if self.engine.view == view:
            return
        self.engine.view = view
        self._refresh_if_paused()

    def set_auto_ice(self, on: bool) -> None:
        self.engine.set_auto_ice(on)
        self.auto_ice_action.setChecked(self.engine.auto_ice)
        if self.source is not None:
            self.toast.show_text("Ice discovery on for videos without a profile" if on else "Ice discovery off")

    def cycle_view(self) -> None:
        views = list(View)
        self.set_view(views[(views.index(self.engine.view) + 1) % len(views)])

    def set_mode(self, mode: Quality) -> None:
        if self.engine.rendered or mode is None or self.engine.mode == mode:
            return
        self.engine.mode = mode
        idx = self.mode_combo.findData(mode)
        if self.mode_combo.currentIndex() != idx:
            self.mode_combo.setCurrentIndex(idx)
        self.toast.show_text(f"{mode.value} mode  ·  detection at {pipeline_settings(mode)['det_width']} px")
        if self.engine.auto_ice:
            self.engine.refresh()
        else:
            self._refresh_if_paused()

    def set_peek(self, on: bool) -> None:
        if self.engine.rendered or self.engine.peek == on:
            return
        self.engine.peek = on
        self.view.overlay.peek = on
        self._refresh_if_paused()
        self.view.update()

    def set_diagnostics(self, on: bool) -> None:
        self.engine.diagnostics = on
        self.stats_label.setVisible(on and self.width() >= 1120)
        self.view.overlay.diagnostics = on
        self.sysmon.set_enabled(on)
        self.diag_action.setChecked(on)
        self._refresh_if_paused()
        self.view.update()

    def set_muted(self, on: bool) -> None:
        self.engine.set_muted(on)
        self.mute_action.setChecked(on)
        self.toast.show_text("Muted" if on else "Sound on")

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def show_shortcuts(self) -> None:
        rows = [("Space", "Play / pause"), ("C", "CleanFeed on / off"), ("O (hold) or click-and-hold", "Peek at original"),
                ("1 / 2 / 3, V", "Processed / Original / Side by side"), ("P", "Quality / Performance"),
                ("← / →", "Back / forward 5 s"), ("F, double-click", "Fullscreen (Esc exits)"),
                ("M", "Mute"), ("D", "Developer diagnostics"), ("Ctrl+O / Ctrl+E", "Open / Export"),
                ("Ctrl+Shift+O", "Play an export without processing it again")]
        html = "<table cellspacing='6'>" + "".join(
            f"<tr><td style='color:#8c8c8c;padding-right:18px'>{k}</td><td>{v}</td></tr>" for k, v in rows) + "</table>"
        box = QMessageBox(self)
        box.setWindowTitle("Keyboard shortcuts")
        box.setText(html)
        box.open()

    def export_dialog(self) -> None:
        if self.engine.rendered:
            return
        if self.source is None:
            self.toast.show_text("Open a video first")
            return
        self.engine.pause()
        self.play_btn.set_playing(False)
        self._export_dialog = ExportDialog(self, self.source.path, self.engine.mode, auto_ice=self.engine.auto_ice)
        self._export_dialog.open()

    # ------------------------------------------------------------------------------------- input
    def keyPressEvent(self, e) -> None:  # noqa: N802
        k = e.key()
        if e.isAutoRepeat() and k == Qt.Key.Key_O:
            return
        if e.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            return super().keyPressEvent(e)
        actions = {
            Qt.Key.Key_Space: self.toggle_play,
            Qt.Key.Key_C: lambda: self.set_cleanfeed(not self.engine.cleanfeed_on),
            Qt.Key.Key_O: lambda: self.set_peek(True),
            Qt.Key.Key_1: lambda: self.set_view(View.PROCESSED),
            Qt.Key.Key_2: lambda: self.set_view(View.ORIGINAL),
            Qt.Key.Key_3: lambda: self.set_view(View.SIDE_BY_SIDE),
            Qt.Key.Key_V: self.cycle_view,
            Qt.Key.Key_P: lambda: self.set_mode(Quality.PERFORMANCE if self.engine.mode == Quality.QUALITY
                                                else Quality.QUALITY),
            Qt.Key.Key_Left: lambda: self.seek_relative(-5),
            Qt.Key.Key_Right: lambda: self.seek_relative(5),
            Qt.Key.Key_Escape: lambda: self.isFullScreen() and self.showNormal(),
        }
        fn = actions.get(k)
        if fn is None:
            return super().keyPressEvent(e)
        fn()

    def keyReleaseEvent(self, e) -> None:  # noqa: N802
        if e.key() == Qt.Key.Key_O and not e.isAutoRepeat():
            self.set_peek(False)
            return
        super().keyReleaseEvent(e)

    def eventFilter(self, obj, e) -> bool:  # noqa: N802
        if e.type() == QEvent.Type.MouseMove:
            self._show_bar()
        return super().eventFilter(obj, e)

    def mouseMoveEvent(self, e) -> None:  # noqa: N802
        self._show_bar()
        super().mouseMoveEvent(e)

    # ------------------------------------------------------------------------------------- bar hide
    def _show_bar(self) -> None:
        self._last_activity = time.perf_counter()
        self.view.unsetCursor()
        if self.source is None or self._bar_visible:
            return
        self._bar_visible = True
        self.control_bar.setGraphicsEffect(self._bar_fx)
        self.control_bar.show()
        self._bar_anim.stop()
        self._bar_anim.setStartValue(self._bar_fx.opacity())
        self._bar_anim.setEndValue(1.0)
        self._bar_anim.start()

    def _hide_bar(self) -> None:
        if not self._bar_visible:
            return
        self._bar_visible = False
        if self.control_bar.graphicsEffect() is None:
            self._bar_fx = QGraphicsOpacityEffect(self.control_bar)
            self._bar_fx.setOpacity(1.0)
            self._bar_anim.setTargetObject(self._bar_fx)
            self.control_bar.setGraphicsEffect(self._bar_fx)
        self._bar_anim.stop()
        self._bar_anim.setStartValue(self._bar_fx.opacity())
        self._bar_anim.setEndValue(0.0)
        self._bar_anim.start()
        self.view.setCursor(Qt.CursorShape.BlankCursor)

    def _bar_anim_done(self) -> None:
        if not self._bar_visible:
            self.control_bar.hide()
        else:
            # drop the effect once fully visible: an opacity effect re-renders the bar on every video frame
            self.control_bar.setGraphicsEffect(None)

    # ------------------------------------------------------------------------------------- timers
    def _tick(self) -> None:
        f = self.engine.tick()
        if f is not None:
            self._opening_at = None
            if self.toast.text() == "Preparing video…":
                self.toast.hide()
            self.view.set_frame(f)
            self.view.repaint()

    def _info(self) -> dict:
        e = self.engine
        resident = e.resident and not e.software_decode
        path = ("GPU-resident (NVDEC to CUDA)" if resident else "FFmpeg pipe") if e.pipeline_ready.is_set() else "…"
        return {"device": e.device, "path": path, "backend": getattr(self.view, "backend", "?"),
                "mode": f"{e.mode.value} (det {pipeline_settings(e.mode)['det_width']} px)",
                "cleanfeed_on": e.cleanfeed_on and not e.rendered, "view": e.view}

    def _update_ui(self) -> None:
        e = self.engine
        if e.pipeline_ready.is_set():
            if e.device == "unavailable":
                self.start_panel.status.setText("Cleanup unavailable  ·  original video only")
                self.start_panel.prepare_button.setEnabled(False)
                self.start_panel.open_button.setText("Open original")
                self.cf_toggle.setText("Original only")
                self.cf_toggle.setChecked(False)
                self.cf_toggle.setEnabled(False)
            else:
                dev = "GPU" if e.device == "cuda" else "CPU"
                self.start_panel.status.setText(f"Engine ready  ·  {dev}" + ("  ·  GPU-resident decode" if e.resident else ""))
        if e.pipeline_error and e.pipeline_error != self._seen_pipeline_error:
            self._seen_pipeline_error = e.pipeline_error
            print(e.pipeline_error, file=sys.stderr)
            if e.device == "unavailable":
                self.toast.show_text("Could not start cleanup. You can still play recordings.", 4000)
            else:
                self.toast.show_text("CleanFeed showed the original frame after a processing error", 3000)
        if self.source is None:
            return
        if self._opening_at is not None and time.perf_counter() - self._opening_at > .35:
            if not self.toast.isVisible() and not e.decode_error:
                self.toast.show_text("Preparing video…", 30000)
        if e.decode_error and e.decode_error != self._seen_decode_error:
            self._opening_at = None
            self.toast.hide()
            self._seen_decode_error = e.decode_error
            print(e.decode_error, file=sys.stderr)
            self.error_handler("Video playback stopped", "This part of the file could not be decoded. "
                               "Try another position or open a different recording.")
        pos = e.display_position()
        dur = e.duration
        self.time_label.setText(f"{fmt_time(pos)} / {fmt_time(dur)}")
        if not self.seek.isSliderDown() and dur > 0:
            self.seek.blockSignals(True)
            self.seek.setValue(int(min(1.0, pos / dur) * self.seek.maximum()))
            self.seek.blockSignals(False)
        self.play_btn.set_playing(e.playing)
        st = e.stats()
        self.view.overlay.stats = st
        self.view.overlay.system = self.sysmon.snapshot
        self.view.overlay.info = self._info()
        self.stats_label.setVisible(e.diagnostics and self.width() >= 1120)
        if e.playing and e.diagnostics:
            parts = [f"screen {st.display_fps:.0f} fps"]
            if st.proc_ms_p50 is not None:
                parts.append(f"{st.proc_ms_p50:.1f} ms")
            if st.e2e_ms_p50 is not None:
                parts.append(f"e2e {st.e2e_ms_p50:.0f} ms")
            parts.append(f"{st.dropped_total} dropped")
            self.stats_label.setText("  ·  ".join(parts))
        if not e.playing:
            self._show_bar() if not self._bar_visible else None
            if self.view.overlay.diagnostics:
                self.view.update()
        elif (time.perf_counter() - self._last_activity > HIDE_AFTER_S and not self.control_bar.underMouse()
              and not self.more_menu.isVisible() and not self.seek.isSliderDown()):
            self._hide_bar()

    def closeEvent(self, e) -> None:  # noqa: N802
        dialog = self._export_dialog
        if dialog is not None and dialog.job is not None and dialog.job.state == "running":
            e.ignore()
            if not dialog._close_after_cancel:
                dialog.finished.connect(lambda: QTimer.singleShot(0, self.close))
            dialog.reject()
            return
        self.tick_timer.stop()
        self.ui_timer.stop()
        self.sysmon.close()
        self.engine.close()
        super().closeEvent(e)

    def sizeHint(self) -> QSize:  # noqa: D102
        return QSize(1280, 760)


def run(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m cleanfeed.app", description="CleanFeed. All the game. None of the noise.")
    ap.add_argument("video", nargs="?", help="video file to open")
    ap.add_argument("--display", choices=["raster", "gl"], help="display backend (default: raster, measured faster)")
    ap.add_argument("--no-audio", action="store_true", help="play without sound (wall clock)")
    ap.add_argument("--bench-display", action="store_true", help="measure both display backends and exit")
    args = ap.parse_args(argv)
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("CleanFeed")
    if args.bench_display:
        from .view import bench_display

        for k, v in bench_display().items():
            print(f"{k:8s} p50 {v:.2f} ms per 1080p frame")
        return 0
    w = MainWindow(enable_audio=not args.no_audio, display=args.display)
    w.show()
    if args.video:
        QTimer.singleShot(0, lambda: w.open_path(args.video))
    return app.exec()
