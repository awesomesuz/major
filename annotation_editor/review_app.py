"""
review_app.py
=============
PyQt5 review tool for the automatic Nepali transcriptions made by audio_to_text.py.

    python review_app.py

The annotations have three levels, each in its own folder inside
nsl_videos_annotations/, with one JSON per video:
    1_original_transcription   what the speech model heard (only read here)
    2_modified_transcription   the corrected transcription
    3_final_annotated_signs    only the signed words, timed to the signing

* The first screen asks what to review:
      Transcription Editor   starts from a copy of level 1, saves to level 2
      Sign Editor            starts from a copy of level 2, saves to level 3
  A video is locked in the Sign Editor until its transcription is done.
* The list always shows every video with its status. Finished videos can be
  opened again. "Save for later" keeps a video in progress, "Done" finishes it.
* In the editor the text of the level below is shown on top (read-only), the
  video under it, and then a horizontally scrollable timeline with two tracks:
      Track 1 = words from the level below
      Track 2 = words you add
* Timeline:  drag a word to move it (also between tracks), drag its left/right
  edge to change start/end, double-click to rename, click the ruler to seek.
  Mouse wheel scrolls left/right, Ctrl+wheel zooms.
  Keys: Space = play/pause, Delete = delete selected word.

All writes are atomic. The app never writes level 1 and audio_to_text.py writes
nothing else, so the app can be used while the transcription is still running.
"""
from __future__ import annotations

import gc
import getpass
import os
import sys

# Windows: the default DirectShow backend cannot play H.264 mp4 without extra
# codecs; Media Foundation can. Must be set before Qt multimedia loads.
os.environ.setdefault("QT_MULTIMEDIA_PREFERRED_PLUGINS", "windowsmediafoundation")

from PyQt5.QtCore import QPoint, QRectF, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QFontMetrics, QKeySequence, QPainter, QPen
from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer
from PyQt5.QtMultimediaWidgets import QVideoWidget
from PyQt5.QtWidgets import (
    QApplication, QButtonGroup, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QShortcut, QSizePolicy, QStackedWidget, QTextEdit, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

# audio_to_text.py (paths, JSON helpers) lives in ./speech_annotator
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "speech_annotator"))
import audio_to_text as core  # noqa: E402

APP_TITLE = "NSL Annotation Review"
SCHEMA_VERSION = 1

TRANSCRIPTION, SIGNS = "transcription", "signs"
MODES = {
    TRANSCRIPTION: {
        "title": "Transcription Editor",
        "about": "Correct what the speech model heard: fix the words and the time each one is spoken.",
        "folder": core.MODIFIED_DIR,
        "source_name": "Original transcription",
        "result_name": "Modified transcription",
        "tracks": ("Speech model", "Added"),
        "color": "#3b6fd8",
    },
    SIGNS: {
        "title": "Sign Editor",
        "about": "Keep only the words that are signed, and move each one to where it is signed.",
        "folder": core.SIGNS_DIR,
        "source_name": "Modified transcription",
        "result_name": "Final signs",
        "tracks": ("From the text", "Added"),
        "color": "#2f9e6e",
    },
}

NOT_STARTED, IN_PROGRESS, CHECK_AGAIN, DONE = "Not started", "In progress", "Text changed, check again", "Done"
LOCKED, NOT_TRANSCRIBED, UNREADABLE = "Locked", "Not transcribed", "Can't be read"
TO_DO = (NOT_STARTED, IN_PROGRESS, CHECK_AGAIN)
STATUS_LOOK = {  # icon, colour
    NOT_STARTED: ("○", "#e8eaed"),
    IN_PROGRESS: ("●", "#f0b429"),
    CHECK_AGAIN: ("!", "#ff8a50"),
    DONE: ("✔", "#5fcf97"),
    LOCKED: ("🔒", "#6f747a"),
    NOT_TRANSCRIBED: ("–", "#6f747a"),
    UNREADABLE: ("✕", "#ff6b6b"),
}
STATUS_HINT = {
    LOCKED: "🔒 Review the transcription of this video first (Transcription Editor).",
    NOT_TRANSCRIBED: "This video has not been transcribed yet.",
    UNREADABLE: "The saved file of this video is damaged and can't be read.",
}
MIN_WORD_LEN = 0.05  # seconds


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def fmt_time(sec: float, decimals: int = 2) -> str:
    sec = max(0.0, sec)
    m, s = divmod(sec, 60)
    width = 2 if decimals == 0 else 3 + decimals
    return f"{int(m):02d}:{s:0{width}.{decimals}f}"


def plain_words(words: list[dict]) -> list[tuple]:
    return [(w["word"], w["start"], w["end"]) for w in words]


class Library:
    """The videos, and their JSON in each level folder. The status of a video is
    worked out from these files, there is no separate progress list."""

    def __init__(self):
        self.names: dict[str, str] = {}  # video_id -> path of its JSON inside a level folder
        self._cache = {}

    def refresh(self):
        self.names = core.json_names(core.find_videos())

    def path(self, folder: str, vid: str):
        return core.ANNOTATIONS_DIR / folder / self.names[vid]

    def read(self, folder: str, vid: str) -> dict | None:
        """The video's JSON in that level folder, or None if there is none yet."""
        path = self.path(folder, vid)
        try:
            st = os.stat(core.long_path(path))
        except FileNotFoundError:
            return None
        key = (st.st_mtime_ns, st.st_size)
        cached = self._cache.get(path)
        if cached and cached[0] == key:
            return cached[1]
        data = core.load_json(path, None)
        if not (isinstance(data, dict) and isinstance(data.get("words"), list)):
            raise ValueError(f"This file is damaged and can't be read:\n{path}")
        self._cache[path] = (key, data)
        return data

    def status(self, mode: str, vid: str) -> str:
        try:
            modified = self.read(core.MODIFIED_DIR, vid)
            if mode == TRANSCRIPTION:
                if modified is not None:
                    return DONE if modified.get("status") == "done" else IN_PROGRESS
                has_original = core.file_exists(self.path(core.ORIGINAL_DIR, vid))
                return NOT_STARTED if has_original else NOT_TRANSCRIBED
            if modified is None or modified.get("status") != "done":
                return LOCKED
            signs = self.read(core.SIGNS_DIR, vid)
            if signs is None:
                return NOT_STARTED
            if signs.get("status") != "done":
                return IN_PROGRESS
            same_text = signs.get("transcription_changed_at") == modified.get("changed_at")
            return DONE if same_text else CHECK_AGAIN
        except (OSError, ValueError):
            return UNREADABLE

    def statuses(self, mode: str) -> dict[str, str]:
        return {vid: self.status(mode, vid) for vid in self.names}

    def open(self, mode: str, vid: str) -> dict:
        """What the editor starts from: the file saved earlier in this mode, or else a
        copy of the level below. Nothing is written until the user saves."""
        below = core.ORIGINAL_DIR if mode == TRANSCRIPTION else core.MODIFIED_DIR
        source = self.read(below, vid) or {}
        saved = self.read(MODES[mode]["folder"], vid)
        if saved is not None:
            words = [dict(w) for w in saved["words"]]
        elif mode == TRANSCRIPTION:
            # the model's times count from the start of the sound, which can start
            # slightly later than the picture
            offset = source.get("audio_offset_sec") or 0.0
            words = [{"word": w["word"], "start": round(max(0.0, w["start"] + offset), 3),
                      "end": round(max(0.0, w["end"] + offset), 3), "track": 0,
                      "original_index": w["index"]} for w in source.get("words", [])]
        else:
            words = [{"word": w["word"], "start": w["start"], "end": w["end"], "track": 0,
                      "spoken_start": w["start"], "spoken_end": w["end"], "sign_id": None}
                     for w in source.get("words", [])]
        return {
            "source": source, "saved": saved, "words": words,
            "duration": (saved or source).get("duration_sec"),
            "text_changed": bool(mode == SIGNS and saved is not None and
                                 saved.get("transcription_changed_at") != source.get("changed_at")),
        }

    def save(self, mode: str, vid: str, opened: dict, words: list[dict], done: bool) -> None:
        now = core.now_iso()
        saved, out = opened["saved"], []
        extra = ("original_index",) if mode == TRANSCRIPTION else ("spoken_start", "spoken_end", "sign_id")
        for w in words:
            out.append({"index": len(out), "word": w["word"].strip(), "start": round(w["start"], 3),
                        "end": round(w["end"], 3), "track": w["track"], **{k: w.get(k) for k in extra}})
        data = {
            "schema_version": SCHEMA_VERSION,
            "video_id": vid,
            "status": "done" if done else "in_progress",
            "duration_sec": opened["duration"],
            "full_text": " ".join(w["word"] for w in out),
            "words": out,
            "reviewer": getpass.getuser(),
            "saved_at": now,
        }
        if mode == TRANSCRIPTION:
            # changes only when the words or their times do, so signs made from this
            # text are not flagged after a save that changed nothing
            same = saved is not None and plain_words(saved["words"]) == plain_words(out)
            data["changed_at"] = saved.get("changed_at") if same else now
        else:
            # the version of the transcription these signs were checked against
            checked = done or saved is None
            data["transcription_changed_at"] = (opened["source"].get("changed_at") if checked
                                                else saved.get("transcription_changed_at"))
        core.atomic_write_json(self.path(MODES[mode]["folder"], vid), data)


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
# Start page: which mode?
# --------------------------------------------------------------------------- #
class ModeCard(QPushButton):
    def __init__(self, mode: str):
        super().__init__()
        info = MODES[mode]
        self.setMinimumSize(320, 210)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(
            f"QPushButton{{background:#26282c;border:2px solid {info['color']};border-radius:12px}}"
            f"QPushButton:hover, QPushButton:focus{{background:#303338}}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 20)
        self.progress = QLabel()
        for lab, text, style in (
                (QLabel(), info["title"], "font-size:22px; font-weight:bold"),
                (QLabel(), info["about"], "font-size:14px; color:#c4c7cc"),
                (self.progress, "", f"font-size:14px; font-weight:bold; color:{QColor(info['color']).lighter(150).name()}")):
            lab.setText(text)
            lab.setWordWrap(True)
            lab.setStyleSheet(f"background:transparent; {style}")
            lab.setAttribute(Qt.WA_TransparentForMouseEvents)
            lay.addWidget(lab)
            if lab is not self.progress:
                lay.addSpacing(6)
        lay.insertStretch(lay.count() - 1)


class StartPage(QWidget):
    modeChosen = pyqtSignal(str)

    def __init__(self, library: Library):
        super().__init__()
        self.library = library
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 30, 40, 30)
        lay.addStretch(2)
        title = QLabel("What do you want to open?")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size:28px; font-weight:bold")
        lay.addWidget(title)
        lay.addSpacing(26)
        row = QHBoxLayout()
        row.setSpacing(24)
        row.addStretch(1)
        self.cards = {}
        for mode in MODES:
            card = ModeCard(mode)
            card.clicked.connect(lambda _c=False, m=mode: self.modeChosen.emit(m))
            row.addWidget(card, 4)
            self.cards[mode] = card
        row.addStretch(1)
        lay.addLayout(row)
        lay.addSpacing(18)
        note = QLabel("A video opens in the Sign Editor only after its transcription is done.")
        note.setAlignment(Qt.AlignCenter)
        note.setStyleSheet("color:#9aa0a6")
        lay.addWidget(note)
        lay.addStretch(3)

    def refresh(self):
        self.library.refresh()
        for mode, card in self.cards.items():
            statuses = list(self.library.statuses(mode).values())
            todo = sum(st in TO_DO for st in statuses)
            card.progress.setText(f"{statuses.count(DONE)} of {len(statuses)} done   ·   {todo} to do")


# --------------------------------------------------------------------------- #
# List page
# --------------------------------------------------------------------------- #
class ListPage(QWidget):
    openRequested = pyqtSignal(str)
    changeModeRequested = pyqtSignal()

    def __init__(self, library: Library):
        super().__init__()
        self.library = library
        self.mode = TRANSCRIPTION
        self.items: dict[str, QTreeWidgetItem] = {}  # video_id -> row
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)

        head = QHBoxLayout()
        self.title = QLabel()
        head.addWidget(self.title, 1)
        change_mode = QPushButton("⇄ Change mode")
        change_mode.setMinimumHeight(32)
        change_mode.clicked.connect(self.changeModeRequested)
        head.addWidget(change_mode)
        lay.addLayout(head)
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
        self.filters = QButtonGroup(self)
        self.filter_btns = {}
        for name in ("All", "To do", "Done"):
            b = QPushButton(name)
            b.setCheckable(True)
            b.setMinimumWidth(90)
            self.filters.addButton(b)
            self.filter_btns[name] = b
            row.addWidget(b)
        self.filter_btns["All"].setChecked(True)
        self.filters.buttonClicked.connect(lambda _b: self.apply_filter())
        self.search = QLineEdit(placeholderText="Search videos or folders…")
        self.search.textChanged.connect(self.apply_filter)
        row.addWidget(self.search, 1)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(lambda: self.refresh())
        row.addWidget(refresh)
        lay.addLayout(row)

        self.list = QTreeWidget()
        self.list.setHeaderLabels(["Status", "Video", "Folder"])
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        self.list.setStyleSheet("font-family:'Nirmala UI'; font-size:15px")
        header = self.list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Interactive)
        self.list.setColumnWidth(2, 300)
        self.list.itemDoubleClicked.connect(lambda it, _c: self.openRequested.emit(it.data(0, Qt.UserRole)))
        self.list.itemSelectionChanged.connect(self._on_select)
        lay.addWidget(self.list, 1)

        self.hint = QLabel()
        self.hint.setStyleSheet("color:#f0b429; font-size:14px")
        lay.addWidget(self.hint)
        self.open_btn = QPushButton("Open selected video")
        self.open_btn.setMinimumHeight(36)
        self.open_btn.clicked.connect(self._open_selected)
        lay.addWidget(self.open_btn)

    def set_mode(self, mode: str):
        self.mode = mode
        self.title.setText(MODES[mode]["title"])
        self.title.setStyleSheet(f"font-size:24px; font-weight:bold; color:{QColor(MODES[mode]['color']).lighter(150).name()}")
        self.refresh()

    def change_folder(self, key: str):
        current = core.VIDEOS_DIR if key == "videos_dir" else core.ANNOTATIONS_DIR
        title = "Select the videos folder" if key == "videos_dir" else "Select the annotations folder"
        path = QFileDialog.getExistingDirectory(self, title, str(current))
        if not path:
            return
        core.configure(**{key: path})
        core.save_settings(**{key: path})
        self.refresh()

    def refresh(self, select: str | None = None):
        """Read the folders again. Keeps the selected video selected."""
        select = select or self.selected_id()
        self.folder_lbls["videos_dir"].setText(str(core.VIDEOS_DIR))
        self.folder_lbls["annotations_dir"].setText(str(core.ANNOTATIONS_DIR))
        self.library.refresh()
        self.items = {}
        rows = []
        for vid, status in self.library.statuses(self.mode).items():
            folder, _, name = vid.rpartition("/")
            icon, color = STATUS_LOOK[status]
            it = QTreeWidgetItem([f"{icon}  {status}", name, folder])
            it.setData(0, Qt.UserRole, vid)
            it.setData(0, Qt.UserRole + 1, status)
            it.setToolTip(1, name)
            it.setToolTip(2, folder)
            it.setForeground(0, QBrush(QColor(color)))
            if status in (LOCKED, NOT_TRANSCRIBED):  # greyed out
                it.setForeground(1, QBrush(QColor(color)))
            it.setForeground(2, QBrush(QColor("#6f747a" if status in (LOCKED, NOT_TRANSCRIBED) else "#9aa0a6")))
            self.items[vid] = it
            rows.append(it)
        self.list.blockSignals(True)
        self.list.clear()
        self.list.addTopLevelItems(rows)
        self.list.blockSignals(False)

        statuses = [self.status_of(it) for it in rows]
        parts = [f"{statuses.count(DONE)} of {len(rows)} done"] if rows else ["No videos found in the videos folder"]
        for status in (IN_PROGRESS, CHECK_AGAIN, LOCKED, NOT_TRANSCRIBED, UNREADABLE):
            if status in statuses:
                parts.append(f"{statuses.count(status)} {status[0].lower() + status[1:]}")
        self.info.setText("   ·   ".join(parts))
        counts = {"All": len(rows), "To do": sum(st in TO_DO for st in statuses), "Done": statuses.count(DONE)}
        for name, b in self.filter_btns.items():
            b.setText(f"{name} ({counts[name]})")
        self.apply_filter()
        self.select(select)

    @staticmethod
    def status_of(it: QTreeWidgetItem) -> str:
        return it.data(0, Qt.UserRole + 1)

    def matches_search(self, vid: str) -> bool:
        return self.search.text().strip().lower() in vid.lower()

    def apply_filter(self):
        wanted = next(name for name, b in self.filter_btns.items() if b.isChecked())
        for vid, it in self.items.items():
            status = self.status_of(it)
            shown = wanted == "All" or (status in TO_DO if wanted == "To do" else status == DONE)
            it.setHidden(not (shown and self.matches_search(vid)))
        self._on_select()

    def next_to_do(self, after: str) -> str | None:
        """The next video to do below this one, among those that match the search."""
        vids = list(self.items)
        k = vids.index(after) + 1 if after in self.items else 0
        for vid in vids[k:] + vids[:k]:
            if vid != after and self.status_of(self.items[vid]) in TO_DO and self.matches_search(vid):
                return vid
        return None

    def select(self, vid: str | None):
        it = self.items.get(vid)
        if it is None or it.isHidden():
            it = next((i for i in self.items.values() if not i.isHidden()), None)
        if it is not None:
            self.list.setCurrentItem(it)
            self.list.scrollToItem(it)
        self._on_select()

    def selected_id(self) -> str | None:
        it = self.list.currentItem()
        return it.data(0, Qt.UserRole) if it and it.isSelected() and not it.isHidden() else None

    def _on_select(self):
        vid = self.selected_id()
        status = self.status_of(self.items[vid]) if vid else None
        self.hint.setText(STATUS_HINT.get(status, ""))
        self.open_btn.setEnabled(vid is not None and status not in (LOCKED, UNREADABLE))

    def _open_selected(self):
        vid = self.selected_id()
        if vid:
            self.openRequested.emit(vid)


# --------------------------------------------------------------------------- #
# Editor page
# --------------------------------------------------------------------------- #
class TextBox(QTextEdit):
    """Read-only text that grows with its content up to a limit, then scrolls."""

    def __init__(self, max_height: int, style: str):
        super().__init__()
        self.max_height = max_height
        self.setReadOnly(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setStyleSheet(style)
        self.document().setDocumentMargin(6)

    def set_text(self, text: str):
        if text != self.toPlainText():
            self.setPlainText(text)
            self._fit()

    def _fit(self):
        self.document().setTextWidth(self.viewport().width())
        self.setFixedHeight(min(self.max_height, int(self.document().size().height()) + 4))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if ev.size().width() != ev.oldSize().width():
            self._fit()


class EditorPage(QWidget):
    closed = pyqtSignal(str)  # "next" | "list"

    def __init__(self, library: Library):
        super().__init__()
        self.library = library
        self.mode = TRANSCRIPTION
        self.video_id: str | None = None
        self.opened: dict | None = None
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
        self.source_lbl = QLabel()
        self.source_lbl.setStyleSheet("color:#9aa0a6; font-size:12px; font-weight:bold")
        left.addWidget(self.source_lbl)
        self.sentence = TextBox(130, "background:#2b2d31; border-radius:6px; color:#ffffff;"
                                     "font-family:'Nirmala UI'; font-size:23px")
        left.addWidget(self.sentence)
        self.changed_lbl = QLabel("The transcription changed after these signs were saved. Your signs were kept: "
                                  "compare them with the text above, then click Done.")
        self.changed_lbl.setWordWrap(True)
        self.changed_lbl.setStyleSheet("color:#ff8a50; font-size:14px")
        left.addWidget(self.changed_lbl)
        left.addStretch()
        top.addLayout(left, 1)

        btns = QGridLayout()
        for k, (text, action, color, tip) in enumerate((
                ("Done && Next", "next", "#2f9e6e", "Mark this video as done and open the next one to do"),
                ("Done", "done", "#2f9e6e", "Mark this video as done and go back to the list"),
                ("Save for later", "later", "#3b6fd8", "Save, but keep the video in progress"),
                ("Cancel", "cancel", "#5f6368", "Go back to the list without saving"))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setMinimumSize(120, 34)
            b.setStyleSheet(f"QPushButton{{background:{color};color:white;border:none;border-radius:5px;font-weight:bold}}"
                            f"QPushButton:hover{{background:{QColor(color).lighter(115).name()}}}")
            b.clicked.connect(lambda _c=False, a=action: self._finish(a))
            btns.addWidget(b, k // 2, k % 2)
        btns.setRowStretch(2, 1)
        top.addLayout(btns)
        root.addLayout(top)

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
        self.track_lbls = []
        for _ in range(2):
            lab = QLabel()
            lab.setFixedHeight(Timeline.TRACK_H)
            lab.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
            lab.setStyleSheet("color:#9aa0a6")
            labels.addWidget(lab)
            self.track_lbls.append(lab)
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
        self.edited_lbl = TextBox(80, "color:#c8e6c9; font-family:'Nirmala UI'; font-size:16px")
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
    def load(self, mode: str, video_id: str) -> bool:
        try:
            opened = self.library.open(mode, video_id)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, APP_TITLE, str(e))
            return False
        self.mode, self.video_id, self.opened = mode, video_id, opened
        self.dirty = False

        info = MODES[mode]
        self.name_lbl.setText(video_id)
        self.source_lbl.setText(info["source_name"])
        for lab, text in zip(self.track_lbls, info["tracks"]):
            lab.setText(text)
        self.sentence.set_text(opened["source"].get("full_text") or "(no speech)")
        self.changed_lbl.setVisible(opened["text_changed"])
        self.timeline.set_data(opened["words"], float(opened["duration"] or 1.0))
        self.timeline.set_zoom(120)
        self.scroll.horizontalScrollBar().setValue(0)
        self._on_select(-1)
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
        self.opened = None
        self.video_id = None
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
            "track": 1,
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
        self.edited_lbl.set_text(f"{MODES[self.mode]['result_name']}: {text or '(no words)'}")

    # ---- save ----
    def save(self, done: bool) -> bool:
        try:
            self.library.save(self.mode, self.video_id, self.opened, self.corrected_words(), done)
        except Exception as e:
            QMessageBox.critical(self, APP_TITLE, f"Save failed, nothing was changed:\n{e}")
            return False
        self.dirty = False
        return True

    def _finish(self, action: str):
        if self.video_id is None:
            return
        if action == "cancel":
            if self.dirty and QMessageBox.question(
                    self, APP_TITLE, "Discard your changes to this video?") != QMessageBox.Yes:
                return
        elif not self.save(done=action != "later"):
            return
        self.release()
        self.closed.emit("next" if action == "next" else "list")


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
        self.library = Library()
        self.start = StartPage(self.library)
        self.list = ListPage(self.library)
        self.editor = EditorPage(self.library)
        for page in (self.start, self.list, self.editor):
            self.stack.addWidget(page)
        self.start.modeChosen.connect(self.show_list)
        self.list.openRequested.connect(self.open_video)
        self.list.changeModeRequested.connect(self.show_start)
        self.editor.closed.connect(self.on_editor_closed)
        self.current: str | None = None  # the video opened last
        self.show_start()

    def show_start(self):
        self.setWindowTitle(APP_TITLE)
        self.start.refresh()
        self.stack.setCurrentWidget(self.start)
        self.start.setFocus()  # no card looks chosen until the user picks one

    def show_list(self, mode: str):
        self.list.set_mode(mode)
        self.show_list_page()

    def open_video(self, vid: str):
        mode = self.list.mode
        status = self.library.status(mode, vid)  # the files may have changed since the list was read
        if status in (LOCKED, UNREADABLE):
            QMessageBox.information(self, APP_TITLE, STATUS_HINT[status])
            return
        if status == NOT_TRANSCRIBED and QMessageBox.question(
                self, APP_TITLE, "This video has not been transcribed yet.\n\n"
                "Open it anyway and add the words yourself? (For videos without sound.)") != QMessageBox.Yes:
            return
        if self.editor.load(mode, vid):
            self.current = vid
            self.stack.setCurrentWidget(self.editor)
            self.setWindowTitle(f"{MODES[mode]['title']} — {vid}")

    def on_editor_closed(self, action: str):
        self.list.refresh(select=self.current)
        self.show_list_page()
        if action == "next":
            vid = self.list.next_to_do(self.current)
            if vid:
                QTimer.singleShot(0, lambda: self.open_video(vid))
            else:
                QMessageBox.information(self, APP_TITLE, "Nothing left to do in this list. 🎉")

    def show_list_page(self):
        self.setWindowTitle(f"{APP_TITLE} — {MODES[self.list.mode]['title']}")
        self.stack.setCurrentWidget(self.list)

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
QPushButton:checked { background:#3b6fd8; border-color:#3b6fd8; }
QTreeWidget { background:#232428; border:1px solid #34373c; }
QTreeWidget::item { padding:6px 0px; }
QTreeWidget::item:selected { background:#33415f; color:#e8eaed; }
QHeaderView::section { background:#2b2d31; color:#9aa0a6; border:none; padding:6px; }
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
            "It is remembered for next time and can be changed later above the video list.")
        path = QFileDialog.getExistingDirectory(None, "Select the videos folder", str(core.APP_DIR))
        if not path:
            return False
        core.configure(videos_dir=path)
        core.save_settings(videos_dir=path)
    core.make_level_folders()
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
