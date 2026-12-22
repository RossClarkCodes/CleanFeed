"""Local review of ice references for a single export."""

from __future__ import annotations

from concurrent.futures import Future
from threading import Event, Thread

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..ice_scan import scan_ice
from . import style


def _scan(result, path, stop):
    try:
        result.set_result(scan_ice(path, stop))
    except Exception as exc:
        result.set_exception(exc)


class IceReview(QDialog):
    def __init__(self, parent, path, samples=None, chosen=None):
        super().__init__(parent)
        self.setWindowTitle("Review ice ads")
        self.resize(680, min(562, self.screen().availableGeometry().height() - 90))
        self.stop = Event()
        self.samples = samples
        self.cards = []
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(21, 18, 21, 18)
        layout.setSpacing(12)
        self.title = QLabel("Looking for ice ads…")
        self.title.setStyleSheet("font-size: 19px; font-weight: 600;")
        layout.addWidget(self.title)
        self.hint = QLabel("Sampling the recording locally. You can cancel without changing this export.")
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: #bebebe;")
        layout.addWidget(self.hint)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        layout.addWidget(self.progress)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet(f"""
            QScrollArea, #tiles {{background: {style.SURFACE}; border: none;}}
            QScrollBar:vertical {{background: #1c1c1c; width: 8px;}}
            QScrollBar::handle:vertical {{background: #626262; min-height: 30px; border-radius: 4px;}}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{height: 0px;}}
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{background: none;}}
        """)
        layout.addWidget(self.scroll, 1)
        buttons = QHBoxLayout()
        self.count = QLabel()
        buttons.addWidget(self.count)
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.apply = QPushButton("Apply to export")
        self.apply.setStyleSheet(f"border: 1px solid {style.MUTED};")
        self.apply.clicked.connect(self.accept)
        self.apply.setEnabled(False)
        buttons.addWidget(self.apply)
        layout.addLayout(buttons)
        if samples is None:
            self.result = Future()
            Thread(target=_scan, args=(self.result, path, self.stop), name="ice-review", daemon=True).start()
            self.timer.start(80)
        else:
            self._populate(range(len(samples)) if chosen is None else chosen)

    def done(self, code):
        self.stop.set()
        self.timer.stop()
        super().done(code)

    def _poll(self):
        if not self.result.done():
            return
        self.timer.stop()
        try:
            self.samples = self.result.result()
        except Exception:
            self.progress.hide()
            self.title.setText("Couldn’t scan this recording")
            self.hint.setText("Check that the file is readable and FFmpeg is installed. You can still close this review.")
            return
        self._populate(())

    @property
    def chosen(self):
        return tuple(i for i, card in enumerate(self.cards) if card.isChecked())

    def _update(self):
        n = len(self.chosen)
        self.count.setText(f"{n} of {len(self.cards)} selected")
        self.apply.setText("Apply to export" if n else "Leave ice unchanged")
        for card in self.cards:
            card.setText("Selected for removal" if card.isChecked() else "Keep on ice")

    def _populate(self, chosen):
        self.progress.hide()
        if not self.samples:
            self.title.setText("No clear ice ads found")
            self.hint.setText("Moving players and rink lines can obscure a logo. Your export settings are unchanged.")
            return
        self.title.setText("Choose which ads to remove")
        self.hint.setText("Select clear sponsor logos only. Leave players, rink markings and team crests unchecked. "
                          "Your choices apply only to this export.")
        body = QWidget()
        body.setObjectName("tiles")
        grid = QGridLayout(body)
        grid.setContentsMargins(1, 1, 5, 1)
        grid.setSpacing(9)
        grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        for i, tile in enumerate(self.samples):
            h, w = tile.shape[:2]
            image = QImage(tile.data, w, h, tile.strides[0], QImage.Format.Format_BGR888)
            pixmap = QPixmap.fromImage(image).scaled(170, 76, Qt.AspectRatioMode.KeepAspectRatio,
                                                      Qt.TransformationMode.SmoothTransformation)
            card = QToolButton()
            card.setCheckable(True)
            card.setChecked(i in chosen)
            card.setAccessibleName(f"Ice reference {i + 1}")
            card.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            card.setFixedSize(192, 114)
            card.setIconSize(QSize(170, 76))
            card.setIcon(QIcon(pixmap))
            card.setStyleSheet(f"""
                QToolButton {{background:#1c1c1c; border:2px solid #363636; border-radius:7px; color:#cccccc;}}
                QToolButton:checked {{background:#1d2c25; color:{style.ON_DOT}; border-color:{style.ON_DOT};}}
                QToolButton:hover, QToolButton:focus {{border-color:#eeeeee;}}
            """)
            card.toggled.connect(self._update)
            grid.addWidget(card, i // 3, i % 3)
            self.cards.append(card)
        self.scroll.setWidget(body)
        self.apply.setEnabled(True)
        self._update()
