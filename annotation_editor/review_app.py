"""
review_app.py
=============
PyQt5 review/approval tool for the automatic Nepali transcriptions made by
audio_to_text.py.

    python review_app.py

* Opens nsl_videos_annotations/main.json and shows the review queue:
      audio_annotated  -  approved
  (videos the speech-to-text step finished, that no human has approved yet).
* Pick a video: the ASR sentence is shown on top (read-only, exactly what the
  speech model heard), the video below it, and a horizontally scrollable
  timeline with two tracks under that:
      Track 1 = words from the speech model
      Track 2 = words you add
* Timeline:  drag a word to move it (also between tracks), drag its left/right
  edge to change start/end, double-click to rename, click the ruler to seek.
  Mouse wheel scrolls left/right, Ctrl+wheel zooms.
  Keys: Space = play/pause, Delete = delete selected word.
* Save && Next / Save && Exit write the corrected words into the video's
  "review" block (status "approved") and add the video to main.json "approved".
  The original ASR words/sentence are never modified.

All writes are atomic and go through the same lock as audio_to_text.py, so the
app can be used while the transcription is still running.
"""
from __future__ import annotations

import copy
import gc
import getpass
import os
import sys

# Windows: the default DirectShow backend cannot play H.264 mp4 without extra
# codecs; Media Foundation can. Must be set before Qt multimedia loads.
os.environ.setdefault("QT_MULTIMEDIA_PREFERRED_PLUGINS", "windowsmediafoundation")

from PyQt5.QtCore import QPoint, QRectF, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QKeySequence, QPainter, QPen
from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
from PyQt5.QtMultimediaWidgets import QVideoWidget
from PyQt5.QtWidgets import (
    QApplication, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QShortcut, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

# audio_to_text.py (paths, JSON helpers) lives in ./speech_annotator
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "speech_annotator"))
import audio_to_text as core  # noqa: E402

APP_TITLE = "NSL Annotation Review"
TRACK_NAMES = ["Speech model", "Added"]
MIN_WORD_LEN = 0.05  # seconds


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def fmt_time(sec: float, decimals: int = 2) -> str:
    sec = max(0.0, sec)
    m, s = divmod(sec, 60)
    width = 2 if decimals == 0 else 3 + decimals
    return f"{int(m):02d}:{s:0{width}.{decimals}f}"


def pending_video_ids() -> list[str]:
    """audio_annotated - approved, in the order they were annotated."""
    main = core.load_main()
    approved = set(main.get("approved", []))
    return [v for v in main.get("audio_annotated", []) if v not in approved]


def load_entry(video_id: str) -> tuple[dict | None, object]:
    ann_path = core.annotation_file_for(core.VIDEOS_DIR / video_id)
    data = core.load_json(ann_path, None) or {}
    for e in data.get("videos", []):
        if e.get("video_id") == video_id:
            return e, ann_path
    return None, ann_path


def words_for_editing(entry: dict) -> list[dict]:
    """Previously saved corrections if there are any, else the ASR words."""
    review = entry.get("review") or {}
    if review.get("corrected_words"):
        return [dict(w) for w in review["corrected_words"]]
    return [
        {
            "word": w["word"],
            "start": float(w["start"]),
            "end": float(w["end"]),
            "track": 0,
            "source": "asr",
            "asr_index": w["index"],
            "low_confidence": bool(w.get("low_confidence")),
        }
        for w in entry.get("words", [])
    ]


# --------------------------------------------------------------------------- #
# Timeline widget
# --------------------------------------------------------------------------- #
class Timeline(QWidget):
    RULER_H = 30
    TRACK_H = 46
    GAP = 8
    EDGE = 7          # px grab zone for resizing
    PAD_RIGHT = 60

    seekRequested = pyqtSignal(float)
    selectionChanged = pyqtSignal(int)
    wordsChanged = pyqtSignal()
    renameRequested = pyqtSignal(int)
    zoomRequested = pyqtSignal(int, int)  # wheel delta, mouse x

    def __init__(self, parent=None):
        super().__init__(parent)
        self.duration = 1.0
        self.pps = 120.0           # pixels per second
        self.words: list[dict] = []
        self.selected = -1
        self.playhead = 0.0
        self._drag = None          # (mode, index, press_x, orig_start, orig_end)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        h = self.RULER_H + 2 * self.TRACK_H + 3 * self.GAP
        self.setFixedHeight(h)
        self._resize()

    # ---- geometry ----
    def _resize(self):
        self.setFixedWidth(int(self.duration * self.pps) + self.PAD_RIGHT)

    def x_of(self, t: float) -> float:
        return 10 + t * self.pps

    def t_of(self, x: float) -> float:
        return (x - 10) / self.pps

    def track_y(self, track: int) -> int:
        return self.RULER_H + self.GAP + track * (self.TRACK_H + self.GAP)

    def word_rect(self, w: dict) -> QRectF:
        x1, x2 = self.x_of(w["start"]), self.x_of(w["end"])
        return QRectF(x1, self.track_y(w["track"]), max(4.0, x2 - x1), self.TRACK_H)

    def track_at(self, y: int) -> int:
        return 0 if y < self.track_y(1) - self.GAP / 2 else 1

    def hit(self, pos: QPoint) -> tuple[int, str]:
        # prefer the selected word, then the top-most (last drawn)
        order = list(range(len(self.words)))
        if 0 <= self.selected < len(self.words):
            order.remove(self.selected)
            order.append(self.selected)
        for i in reversed(order):
            r = self.word_rect(self.words[i])
            if r.adjusted(-2, 0, 2, 0).contains(pos.x(), pos.y()):
                if pos.x() <= r.left() + self.EDGE:
                    return i, "left"
                if pos.x() >= r.right() - self.EDGE:
                    return i, "right"
                return i, "move"
        return -1, ""

    # ---- public API ----
    def set_data(self, words: list[dict], duration: float):
        self.words = words
        self.duration = max(duration, max((w["end"] for w in words), default=0) + 0.5, 1.0)
        self.selected = -1
        self.playhead = 0.0
        self._resize()
        self.update()

    def set_duration(self, duration: float):
        if duration > self.duration:
            self.duration = duration
            self._resize()
            self.update()

    def set_zoom(self, pps: float):
        self.pps = max(20.0, min(1200.0, pps))
        self._resize()
        self.update()

    def set_playhead(self, t: float):
        self.playhead = t
        self.update()

    def select(self, i: int):
        self.selected = i
        self.selectionChanged.emit(i)
        self.update()

    # ---- painting ----
    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        vis = ev.rect()
        p.fillRect(vis, QColor("#1e1f22"))

        # ruler
        p.fillRect(QRectF(vis.left(), 0, vis.width(), self.RULER_H), QColor("#2b2d31"))
        step = 1.0
        for s in (0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60):
            if s * self.pps >= 70:
                step = s
                break
        minor = step / 5
        t0 = max(0.0, self.t_of(vis.left()) - step)
        t1 = min(self.duration, self.t_of(vis.right()) + step)
        p.setFont(QFont("Segoe UI", 8))
        k = int(t0 / minor)
        while k * minor <= t1:
            t = k * minor
            x = self.x_of(t)
            major = abs((t / step) - round(t / step)) < 1e-6
            p.setPen(QPen(QColor("#9aa0a6" if major else "#5f6368"), 1))
            p.drawLine(int(x), self.RULER_H - (12 if major else 5), int(x), self.RULER_H)
            if major:
                p.drawText(int(x) + 3, 12, fmt_time(t, 1 if step < 1 else 0))
            k += 1

        # tracks
        for tr in range(2):
            y = self.track_y(tr)
            p.fillRect(QRectF(vis.left(), y, vis.width(), self.TRACK_H),
                       QColor("#26282c" if tr == 0 else "#23262b"))
        end_x = self.x_of(self.duration)
        p.fillRect(QRectF(end_x, self.RULER_H, max(0, vis.right() - end_x), self.height()),
                   QColor(0, 0, 0, 90))

        # words
        fm = QFontMetrics(QFont("Nirmala UI", 11))
        p.setFont(QFont("Nirmala UI", 11))
        for i, w in enumerate(self.words):
            r = self.word_rect(w)
            if r.right() < vis.left() - 5 or r.left() > vis.right() + 5:
                continue
            base = QColor("#3b6fd8") if w["track"] == 0 else QColor("#2f9e6e")
            if w.get("low_confidence") and w.get("source") == "asr":
                base = QColor("#b9772a")
            if i == self.selected:
                base = base.lighter(135)
            p.setPen(QPen(QColor("#ffffff") if i == self.selected else base.darker(140),
                          2 if i == self.selected else 1))
            p.setBrush(base)
            p.drawRoundedRect(r, 5, 5)
            # resize handles
            p.fillRect(QRectF(r.left() + 1, r.top() + 8, 3, r.height() - 16), QColor(255, 255, 255, 70))
            p.fillRect(QRectF(r.right() - 4, r.top() + 8, 3, r.height() - 16), QColor(255, 255, 255, 70))
            p.setPen(QColor("#ffffff"))
            text = fm.elidedText(w["word"], Qt.ElideRight, int(r.width()) - 10)
            p.drawText(r.adjusted(6, 2, -4, -16), Qt.AlignLeft | Qt.AlignVCenter, text)
            p.setFont(QFont("Segoe UI", 7))
            p.setPen(QColor(255, 255, 255, 170))
            if r.width() > 70:
                p.drawText(r.adjusted(6, 0, -4, -3), Qt.AlignLeft | Qt.AlignBottom,
                           f"{w['start']:.2f}–{w['end']:.2f}")
            p.setFont(QFont("Nirmala UI", 11))

        # playhead
        x = self.x_of(self.playhead)
        p.setPen(QPen(QColor("#ff4d4d"), 2))
        p.drawLine(int(x), 0, int(x), self.height())
        p.end()

    # ---- mouse ----
    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        if ev.y() < self.RULER_H:
            self.seekRequested.emit(max(0.0, min(self.duration, self.t_of(ev.x()))))
            self._drag = ("seek",)
            return
        i, mode = self.hit(ev.pos())
        self.select(i)
        if i >= 0:
            w = self.words[i]
            self._drag = (mode, i, ev.x(), w["start"], w["end"])
        else:
            self.seekRequested.emit(max(0.0, min(self.duration, self.t_of(ev.x()))))
            self._drag = None

    def mouseMoveEvent(self, ev):
        if not self._drag:
            i, mode = self.hit(ev.pos())
            self.setCursor(Qt.SizeHorCursor if mode in ("left", "right")
                           else Qt.OpenHandCursor if mode == "move" else Qt.ArrowCursor)
            if i >= 0:
                w = self.words[i]
                self.setToolTip(f"{w['word']}\n{w['start']:.3f}s → {w['end']:.3f}s")
            else:
                self.setToolTip("")
            return
        if self._drag[0] == "seek":
            self.seekRequested.emit(max(0.0, min(self.duration, self.t_of(ev.x()))))
            return
        mode, i, x0, s0, e0 = self._drag
        dt = (ev.x() - x0) / self.pps
        w = self.words[i]
        if mode == "move":
            length = e0 - s0
            s = max(0.0, min(self.duration - length, s0 + dt))
            w["start"], w["end"] = round(s, 3), round(s + length, 3)
            w["track"] = self.track_at(ev.y())
            self.setCursor(Qt.ClosedHandCursor)
        elif mode == "left":
            w["start"] = round(max(0.0, min(e0 - MIN_WORD_LEN, s0 + dt)), 3)
        elif mode == "right":
            w["end"] = round(min(self.duration, max(s0 + MIN_WORD_LEN, e0 + dt)), 3)
        self.wordsChanged.emit()
        self.update()

    def mouseReleaseEvent(self, ev):
        self._drag = None
        self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, ev):
        i, _ = self.hit(ev.pos())
        if i >= 0:
            self.renameRequested.emit(i)

    def wheelEvent(self, ev):
        if ev.modifiers() & Qt.ControlModifier:
            self.zoomRequested.emit(ev.angleDelta().y(), ev.x())
            ev.accept()
        else:
            ev.ignore()  # let the scroll area handle it (scrolls horizontally)


class HScrollArea(QScrollArea):
    """Scroll area that only scrolls horizontally; the wheel scrolls left/right."""

    def __init__(self):
        super().__init__()
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setWidgetResizable(False)
        self.setFrameShape(QFrame.NoFrame)

    def wheelEvent(self, ev):
        d = ev.angleDelta().y() or ev.angleDelta().x()
        bar = self.horizontalScrollBar()
        bar.setValue(bar.value() - d)
        ev.accept()


# --------------------------------------------------------------------------- #
# Queue page
# --------------------------------------------------------------------------- #
class QueuePage(QWidget):
    openRequested = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        title = QLabel("Review queue")
        title.setStyleSheet("font-size:24px; font-weight:bold")
        lay.addWidget(title)
        self.info = QLabel()
        self.info.setStyleSheet("color:#9aa0a6")
        lay.addWidget(self.info)

        # folders (per computer, remembered in settings.json)
        self.folder_lbls = {}
        for key, title in (("videos_dir", "Videos folder"), ("annotations_dir", "Annotations folder")):
            frow = QHBoxLayout()
            name = QLabel(title + ":")
            name.setStyleSheet("color:#9aa0a6")
            name.setFixedWidth(130)
            frow.addWidget(name)
            path_lbl = QLabel()
            path_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            path_lbl.setStyleSheet("font-family:'Nirmala UI'")
            frow.addWidget(path_lbl, 1)
            change = QPushButton("Change…")
            change.clicked.connect(lambda _c=False, k=key: self.change_folder(k))
            frow.addWidget(change)
            lay.addLayout(frow)
            self.folder_lbls[key] = path_lbl

        row = QHBoxLayout()
        self.search = QLineEdit(placeholderText="Search videos…")
        self.search.textChanged.connect(self.apply_filter)
        row.addWidget(self.search, 1)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        row.addWidget(refresh)
        lay.addLayout(row)

        self.list = QListWidget()
        self.list.setStyleSheet("font-family:'Nirmala UI'; font-size:15px")
        self.list.itemDoubleClicked.connect(lambda it: self.openRequested.emit(it.data(Qt.UserRole)))
        lay.addWidget(self.list, 1)

        open_btn = QPushButton("Open selected video")
        open_btn.setMinimumHeight(36)
        open_btn.clicked.connect(self._open_selected)
        lay.addWidget(open_btn)

    def change_folder(self, key: str):
        current = core.VIDEOS_DIR if key == "videos_dir" else core.ANNOTATIONS_DIR
        title = "Select the videos folder" if key == "videos_dir" else "Select the annotations folder"
        path = QFileDialog.getExistingDirectory(self, title, str(current))
        if not path:
            return
        core.configure(**{key: path})
        core.save_settings(**{key: path})
        self.refresh()

    def refresh(self):
        self.folder_lbls["videos_dir"].setText(str(core.VIDEOS_DIR))
        self.folder_lbls["annotations_dir"].setText(str(core.ANNOTATIONS_DIR))
        main = core.load_main()
        pend = pending_video_ids()
        self.info.setText(
            f"{len(pend)} waiting for review   ·   "
            f"{len(main.get('audio_annotated', []))} transcribed   ·   "
            f"{len(main.get('approved', []))} approved   "
            f"(list = audio_annotated − approved; double-click to open)")
        self.list.clear()
        for vid in pend:
            it = QListWidgetItem(vid)
            it.setData(Qt.UserRole, vid)
            self.list.addItem(it)
        if self.list.count():
            self.list.setCurrentRow(0)
        self.apply_filter()

    def apply_filter(self):
        q = self.search.text().strip().lower()
        for i in range(self.list.count()):
            it = self.list.item(i)
            it.setHidden(bool(q) and q not in it.text().lower())

    def _open_selected(self):
        it = self.list.currentItem()
        if it and not it.isHidden():
            self.openRequested.emit(it.data(Qt.UserRole))


# --------------------------------------------------------------------------- #
# Editor page
# --------------------------------------------------------------------------- #
class EditorPage(QWidget):
    closed = pyqtSignal(str)  # "next" | "exit" | "cancel"

    def __init__(self):
        super().__init__()
        self.video_id: str | None = None
        self.entry: dict | None = None
        self.original_words: list[dict] = []
        self.dirty = False
        self._updating = False
        self._stop_at: float | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 8, 12, 6)
        root.setSpacing(6)

        # ---- top: sentence + action buttons ----
        top = QHBoxLayout()
        left = QVBoxLayout()
        self.name_lbl = QLabel()
        self.name_lbl.setStyleSheet("color:#9aa0a6; font-family:'Nirmala UI'; font-size:13px")
        left.addWidget(self.name_lbl)
        self.sentence = QLabel()
        self.sentence.setWordWrap(True)
        self.sentence.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.sentence.setStyleSheet(
            "background:#2b2d31; border-radius:6px; padding:8px 12px; color:#ffffff;"
            "font-family:'Nirmala UI'; font-size:23px")
        self.sentence.setToolTip("What the speech model heard (original, never changed)")
        left.addWidget(self.sentence)
        top.addLayout(left, 1)

        btns = QVBoxLayout()
        self.save_next = QPushButton("Save && Next")
        self.save_exit = QPushButton("Save && Exit")
        self.cancel = QPushButton("Cancel")
        for b, color in ((self.save_next, "#2f9e6e"), (self.save_exit, "#3b6fd8"), (self.cancel, "#5f6368")):
            b.setMinimumSize(140, 34)
            b.setStyleSheet(f"QPushButton{{background:{color};color:white;border:none;border-radius:5px;font-weight:bold}}"
                            f"QPushButton:hover{{background:{QColor(color).lighter(115).name()}}}")
            btns.addWidget(b)
        btns.addStretch()
        top.addLayout(btns)
        root.addLayout(top)

        self.save_next.clicked.connect(lambda: self._finish("next"))
        self.save_exit.clicked.connect(lambda: self._finish("exit"))
        self.cancel.clicked.connect(lambda: self._finish("cancel"))

        # ---- video ----
        self.video = QVideoWidget()
        self.video.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video.setMinimumHeight(140)
        self.video.setStyleSheet("background:black")
        root.addWidget(self.video, 1)

        self.player = QMediaPlayer(self)
        self.player.setVideoOutput(self.video)
        self.player.setNotifyInterval(30)
        self.player.positionChanged.connect(self._on_position)
        self.player.durationChanged.connect(lambda d: self.timeline.set_duration(d / 1000))
        self.player.stateChanged.connect(self._on_state)
        self.player.error.connect(lambda _e: QMessageBox.warning(
            self, APP_TITLE, f"Cannot play video:\n{self.player.errorString()}"))

        # ---- transport + edit buttons ----
        bar = QHBoxLayout()
        self.play_btn = QPushButton("▶ Play")
        self.play_btn.setMinimumWidth(90)
        self.play_btn.clicked.connect(self.toggle_play)
        bar.addWidget(self.play_btn)
        self.play_word_btn = QPushButton("▶ Play word")
        self.play_word_btn.clicked.connect(self.play_selected_word)
        bar.addWidget(self.play_word_btn)
        self.time_lbl = QLabel("00:00.00 / 00:00.00")
        self.time_lbl.setStyleSheet("font-family:Consolas; font-size:15px")
        bar.addWidget(self.time_lbl)
        bar.addSpacing(16)
        bar.addWidget(QLabel("Zoom"))
        zo = QPushButton("−")
        zi = QPushButton("+")
        for b in (zo, zi):
            b.setFixedWidth(32)
        zo.clicked.connect(lambda: self.zoom(1 / 1.4))
        zi.clicked.connect(lambda: self.zoom(1.4))
        bar.addWidget(zo)
        bar.addWidget(zi)
        bar.addStretch()
        self.add_btn = QPushButton("＋ Add word")
        self.add_btn.clicked.connect(self.add_word)
        self.del_btn = QPushButton("✕ Delete word")
        self.del_btn.clicked.connect(self.delete_word)
        bar.addWidget(self.add_btn)
        bar.addWidget(self.del_btn)
        root.addLayout(bar)

        # ---- selected word fields ----
        fields = QHBoxLayout()
        fields.addWidget(QLabel("Word"))
        self.word_edit = QLineEdit()
        self.word_edit.setStyleSheet("font-family:'Nirmala UI'; font-size:17px")
        self.word_edit.textEdited.connect(self._on_word_text)
        fields.addWidget(self.word_edit, 2)
        fields.addWidget(QLabel("Start (s)"))
        self.start_spin = QDoubleSpinBox(decimals=3, singleStep=0.01, maximum=100000)
        self.start_spin.valueChanged.connect(self._on_spin)
        fields.addWidget(self.start_spin)
        fields.addWidget(QLabel("End (s)"))
        self.end_spin = QDoubleSpinBox(decimals=3, singleStep=0.01, maximum=100000)
        self.end_spin.valueChanged.connect(self._on_spin)
        fields.addWidget(self.end_spin)
        root.addLayout(fields)

        # ---- timeline (2 tracks, horizontal scroll only) ----
        tl_row = QHBoxLayout()
        tl_row.setSpacing(0)
        labels = QVBoxLayout()
        labels.setSpacing(0)
        labels.setContentsMargins(0, 0, 6, 0)
        labels.addSpacing(Timeline.RULER_H + Timeline.GAP)
        for i, n in enumerate(TRACK_NAMES):
            lab = QLabel(n)
            lab.setFixedHeight(Timeline.TRACK_H)
            lab.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
            lab.setStyleSheet("color:#9aa0a6")
            labels.addWidget(lab)
            labels.addSpacing(Timeline.GAP)
        labels.addStretch()
        tl_row.addLayout(labels)

        self.timeline = Timeline()
        self.scroll = HScrollArea()
        self.scroll.setWidget(self.timeline)
        self.scroll.setFixedHeight(self.timeline.height() + self.scroll.horizontalScrollBar().sizeHint().height() + 2)
        tl_row.addWidget(self.scroll, 1)
        root.addLayout(tl_row)

        self.timeline.seekRequested.connect(self.seek)
        self.timeline.selectionChanged.connect(self._on_select)
        self.timeline.wordsChanged.connect(self._on_words_changed)
        self.timeline.renameRequested.connect(self._focus_word_edit)
        self.timeline.zoomRequested.connect(self._wheel_zoom)

        # ---- live edited sentence ----
        self.edited_lbl = QLabel()
        self.edited_lbl.setWordWrap(True)
        self.edited_lbl.setStyleSheet("color:#c8e6c9; font-family:'Nirmala UI'; font-size:16px")
        root.addWidget(self.edited_lbl)

        hint = QLabel("Drag a word to move it (also to the other track) · drag its edges to change start/end · "
                      "double-click to rename · click the ruler to seek · wheel = scroll, Ctrl+wheel = zoom · "
                      "Space = play/pause · Delete = delete word")
        hint.setStyleSheet("color:#6f747a; font-size:11px")
        hint.setWordWrap(True)
        root.addWidget(hint)

        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle_play)
        QShortcut(QKeySequence(Qt.Key_Delete), self, activated=self.delete_word)

        self._on_select(-1)

    # ---- loading / releasing ----
    def load(self, video_id: str) -> bool:
        entry, _ = load_entry(video_id)
        if entry is None:
            QMessageBox.warning(self, APP_TITLE, f"No annotation found for:\n{video_id}")
            return False
        self.video_id = video_id
        self.entry = entry
        words = words_for_editing(entry)
        self.original_words = copy.deepcopy(words)
        self.dirty = False

        self.name_lbl.setText(video_id)
        self.sentence.setText(entry.get("full_text") or "(no speech detected)")
        self.timeline.set_data(words, float(entry.get("duration_sec") or 1.0))
        self.timeline.set_zoom(120)
        self.scroll.horizontalScrollBar().setValue(0)
        self._refresh_edited()

        path = core.VIDEOS_DIR / video_id
        self.player.setMedia(QMediaContent(QUrl.fromLocalFile(str(path))))
        self.player.pause()  # loads first frame
        return True

    def release(self):
        """Free the video from memory."""
        self.player.stop()
        self.player.setMedia(QMediaContent())
        self.timeline.set_data([], 1.0)
        self.entry = None
        self.video_id = None
        self.original_words = []
        self.dirty = False
        gc.collect()

    # ---- playback ----
    def toggle_play(self):
        if self.video_id is None:
            return
        self._stop_at = None
        if self.player.state() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def play_selected_word(self):
        i = self.timeline.selected
        if i < 0:
            return
        w = self.timeline.words[i]
        self.player.setPosition(int(w["start"] * 1000))
        self._stop_at = w["end"]
        self.player.play()

    def seek(self, t: float):
        self._stop_at = None
        self.player.setPosition(int(t * 1000))
        self.timeline.set_playhead(t)
        self._update_time_lbl(t)

    def _on_position(self, ms: int):
        t = ms / 1000
        if self._stop_at is not None and t >= self._stop_at:
            self.player.pause()
            self._stop_at = None
        self.timeline.set_playhead(t)
        self._update_time_lbl(t)
        if self.player.state() == QMediaPlayer.PlayingState:  # keep playhead visible
            x = int(self.timeline.x_of(t))
            bar = self.scroll.horizontalScrollBar()
            vw = self.scroll.viewport().width()
            if x < bar.value() or x > bar.value() + vw - 40:
                bar.setValue(max(0, x - 60))

    def _on_state(self, st):
        self.play_btn.setText("⏸ Pause" if st == QMediaPlayer.PlayingState else "▶ Play")

    def _update_time_lbl(self, t: float):
        self.time_lbl.setText(f"{fmt_time(t)} / {fmt_time(self.timeline.duration)}")

    # ---- zoom ----
    def zoom(self, factor: float, anchor_x: int | None = None):
        bar = self.scroll.horizontalScrollBar()
        if anchor_x is None:
            anchor_x = bar.value() + self.scroll.viewport().width() // 2
        t = self.timeline.t_of(anchor_x)
        offset = anchor_x - bar.value()
        self.timeline.set_zoom(self.timeline.pps * factor)
        bar.setValue(int(self.timeline.x_of(t) - offset))

    def _wheel_zoom(self, delta: int, x: int):
        self.zoom(1.25 if delta > 0 else 1 / 1.25, x)

    # ---- word editing ----
    def _on_select(self, i: int):
        has = i >= 0
        for w in (self.word_edit, self.start_spin, self.end_spin, self.del_btn, self.play_word_btn):
            w.setEnabled(has)
        self._updating = True
        if has:
            w = self.timeline.words[i]
            self.word_edit.setText(w["word"])
            self.start_spin.setValue(w["start"])
            self.end_spin.setValue(w["end"])
        else:
            self.word_edit.clear()
            self.start_spin.setValue(0)
            self.end_spin.setValue(0)
        self._updating = False

    def _on_words_changed(self):
        self.dirty = True
        self._on_select(self.timeline.selected)
        self._refresh_edited()

    def _on_word_text(self, text: str):
        i = self.timeline.selected
        if i < 0 or self._updating:
            return
        self.timeline.words[i]["word"] = text.strip()
        self.timeline.words[i]["low_confidence"] = False
        self.dirty = True
        self.timeline.update()
        self._refresh_edited()

    def _on_spin(self, _v):
        i = self.timeline.selected
        if i < 0 or self._updating:
            return
        s, e = round(self.start_spin.value(), 3), round(self.end_spin.value(), 3)
        if e - s < MIN_WORD_LEN:
            e = round(s + MIN_WORD_LEN, 3)
        w = self.timeline.words[i]
        w["start"], w["end"] = s, e
        self.timeline.set_duration(e + 0.5)
        self.dirty = True
        self.timeline.update()
        self._refresh_edited()

    def _focus_word_edit(self, i: int):
        self.timeline.select(i)
        self.word_edit.setFocus()
        self.word_edit.selectAll()

    def add_word(self):
        if self.video_id is None:
            return
        t = self.timeline.playhead
        end = min(t + 0.5, self.timeline.duration)
        if end - t < MIN_WORD_LEN:
            t = max(0.0, end - 0.5)
        self.timeline.words.append({
            "word": "नयाँ", "start": round(t, 3), "end": round(end, 3),
            "track": 1, "source": "added", "asr_index": None, "low_confidence": False,
        })
        self.dirty = True
        self.timeline.select(len(self.timeline.words) - 1)
        self._refresh_edited()
        self._focus_word_edit(len(self.timeline.words) - 1)

    def delete_word(self):
        i = self.timeline.selected
        if i < 0:
            return
        del self.timeline.words[i]
        self.dirty = True
        self.timeline.select(-1)
        self._refresh_edited()

    def corrected_words(self) -> list[dict]:
        words = sorted(self.timeline.words, key=lambda w: (w["start"], w["track"]))
        return [w for w in words if w["word"].strip()]

    def _refresh_edited(self):
        text = " ".join(w["word"] for w in self.corrected_words())
        self.edited_lbl.setText(f"Edited: {text}" if text else "Edited: (no words)")

    # ---- save ----
    def save(self) -> bool:
        vid = self.video_id
        words = self.corrected_words()
        out_words = [
            {"index": k, "word": w["word"].strip(), "start": round(w["start"], 3),
             "end": round(w["end"], 3), "track": w["track"], "source": w.get("source", "added"),
             "asr_index": w.get("asr_index")}
            for k, w in enumerate(words)
        ]
        edited = [(w["word"], w["start"], w["end"]) for w in words] != \
                 [(w["word"], w["start"], w["end"]) for w in
                  sorted(self.original_words, key=lambda w: (w["start"], w["track"]))]
        try:
            with core.annotations_lock():
                entry, ann_path = None, core.annotation_file_for(core.VIDEOS_DIR / vid)
                data = core.load_json(ann_path, None)
                for e in (data or {}).get("videos", []):
                    if e.get("video_id") == vid:
                        entry = e
                if entry is None:
                    raise RuntimeError(f"entry for {vid} disappeared from {ann_path.name}")
                review = entry.setdefault("review", {})
                review.update({
                    "status": "approved",
                    "edited": edited or bool(review.get("edited")),
                    "corrected_full_text": " ".join(w["word"] for w in out_words),
                    "corrected_words": out_words,
                    "reviewer": getpass.getuser(),
                    "reviewed_at": core.now_iso(),
                })
                review.setdefault("notes", "")
                data["updated_at"] = core.now_iso()
                core.atomic_write_json(ann_path, data)

                main = core.load_main()
                if vid not in main["approved"]:
                    main["approved"].append(vid)
                core.save_main(main)
        except Exception as e:
            QMessageBox.critical(self, APP_TITLE, f"Save failed, nothing was changed:\n{e}")
            return False
        self.dirty = False
        return True

    def _finish(self, action: str):
        if action == "cancel":
            if self.dirty and QMessageBox.question(
                    self, APP_TITLE, "Discard your changes to this video?") != QMessageBox.Yes:
                return
        elif not self.save():
            return
        self.release()
        self.closed.emit(action)


# --------------------------------------------------------------------------- #
# Main window
# --------------------------------------------------------------------------- #
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        # Fit the window to the screen (laptop screens with scaling are small).
        avail = QApplication.primaryScreen().availableGeometry()
        w = min(1280, int(avail.width() * 0.95))
        h = min(860, int(avail.height() * 0.92))
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.queue = QueuePage()
        self.editor = EditorPage()
        self.stack.addWidget(self.queue)
        self.stack.addWidget(self.editor)
        self.queue.openRequested.connect(self.open_video)
        self.editor.closed.connect(self.on_editor_closed)
        self.queue.refresh()

    def open_video(self, vid: str):
        if self.editor.load(vid):
            self.stack.setCurrentWidget(self.editor)
            self.setWindowTitle(f"{APP_TITLE} — {vid}")

    def on_editor_closed(self, action: str):
        self.setWindowTitle(APP_TITLE)
        if action == "exit":
            self.close()
            return
        self.queue.refresh()  # re-read main.json from disk: start fresh
        self.stack.setCurrentWidget(self.queue)
        if action == "next":
            pend = pending_video_ids()
            if pend:
                QTimer.singleShot(0, lambda: self.open_video(pend[0]))
            else:
                QMessageBox.information(self, APP_TITLE, "All transcribed videos are approved. 🎉")

    def closeEvent(self, ev):
        if self.stack.currentWidget() is self.editor and self.editor.dirty:
            if QMessageBox.question(self, APP_TITLE, "You have unsaved changes. Quit anyway?") != QMessageBox.Yes:
                ev.ignore()
                return
        self.editor.release()
        ev.accept()


DARK_QSS = """
QWidget { background:#1b1c1f; color:#e8eaed; font-family:'Segoe UI'; font-size:13px; }
QPushButton { background:#34373c; border:1px solid #44474d; border-radius:5px; padding:5px 12px; }
QPushButton:hover { background:#3d4046; }
QPushButton:disabled { color:#6f747a; background:#2a2c30; }
QLineEdit, QDoubleSpinBox { background:#2b2d31; border:1px solid #44474d; border-radius:4px; padding:4px; }
QListWidget { background:#232428; border:1px solid #34373c; }
QListWidget::item { padding:6px; }
QListWidget::item:selected { background:#3b6fd8; }
QScrollBar:horizontal { height:14px; background:#232428; }
QScrollBar::handle:horizontal { background:#4a4d53; border-radius:6px; min-width:40px; }
QScrollBar:vertical { width:14px; background:#232428; }
QScrollBar::handle:vertical { background:#4a4d53; border-radius:6px; min-height:40px; }
QScrollBar::add-page, QScrollBar::sub-page { background:none; }
QScrollBar::add-line, QScrollBar::sub-line { width:0; height:0; }
"""


def ensure_folders() -> bool:
    """First run on a new computer: ask where the videos are (saved in settings.json)."""
    if not core.VIDEOS_DIR.is_dir():
        QMessageBox.information(
            None, APP_TITLE,
            "Select the folder that contains the NSL videos\n"
            "(the folder with Bloomlibrary_videos, YT, Youtube_videos …).\n\n"
            "It is remembered for next time and can be changed later on the first screen.")
        path = QFileDialog.getExistingDirectory(None, "Select the videos folder", str(core.APP_DIR))
        if not path:
            return False
        core.configure(videos_dir=path)
        core.save_settings(videos_dir=path)
    core.ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    return True


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    # Use Windows' real scale (e.g. 150%) instead of rounding it up to 200%,
    # which made everything too big to fit on a laptop screen.
    if hasattr(QApplication, "setHighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    if not ensure_folders():
        sys.exit(0)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
