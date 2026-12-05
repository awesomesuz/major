"""
NSL Dictionary Extractor (PyQt5)

For each folder in collections/:
  1. Folder screen: Previous folder / Start this folder / Next folder / Search folder / Exit
  2. All pages are read automatically, in filename number order (img45_25 before img45_55).
     The first page holds the category title.
  3. Review: the pages (◀ ▶ to go through them) beside the JSON, which is editable.
     OK — save renumbers the signs 1, 2, 3… and saves.
  4. Everything about that folder is forgotten, then the next folder is shown.

Run:  python dictionary/extractor.py
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytesseract
from PyQt5.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QImageReader, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import page_reader

# ============================================================
# PATHS AND SETTINGS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
COLLECTIONS_DIR = BASE_DIR / "collections"
OUTPUT_DIR = BASE_DIR / "extracted_data"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PAGE_WORKERS = 3          # pages read at the same time
DISPLAY_MAX_WIDTH = 1800  # page preview is shrunk to this width to save memory

TESSERACT_CANDIDATES = [
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
]


# ============================================================
# HELPERS
# ============================================================
def natural_sort_key(value: str):
    """Numbers compare as numbers: img45_25.jpg comes before img45_55.png, page2 before page10."""
    parts = re.split(r"(\d+)", value)
    return tuple((0, int(part)) if part.isdigit() else (1, part.casefold()) for part in parts)


def safe_filename(value: str) -> str:
    name = value.strip().casefold()
    name = re.sub(r"[^\w\u0900-\u097F]+", "_", name).strip("_")
    return (name or "category") + ".json"


SECONDARY_KEYS = ("english", "nepali", "roman")  # roman = Nepali written in English letters, e.g. "hunxa"


def empty_secondary() -> dict:
    return {key: [] for key in SECONDARY_KEYS}


def secondary_problem(sign: dict) -> str | None:
    """Describe what is wrong with a sign's secondary_words, or None if it is fine."""
    value = sign.get("secondary_words")
    if not isinstance(value, dict):
        return 'must be { "english": [...], "nepali": [...], "roman": [...] }'
    if set(value) != set(SECONDARY_KEYS):
        wrong = sorted(set(value) - set(SECONDARY_KEYS))
        missing = sorted(set(SECONDARY_KEYS) - set(value))
        parts = ([f"unknown key {', '.join(wrong)}"] if wrong else []) + ([f"missing {', '.join(missing)}"] if missing else [])
        return "; ".join(parts)
    for key in SECONDARY_KEYS:
        if not isinstance(value[key], list) or not all(isinstance(w, str) for w in value[key]):
            return f'"{key}" must be a list of words in quotes, e.g. ["word1", "word2"]'
    return None


def normalize_word(value) -> str:
    return " ".join(str(value or "").casefold().split())


def list_collections() -> list[Path]:
    if not COLLECTIONS_DIR.is_dir():
        return []
    return sorted((p.resolve() for p in COLLECTIONS_DIR.iterdir() if p.is_dir()), key=lambda p: natural_sort_key(p.name))


def list_images(folder: Path) -> list[Path]:
    return sorted(
        (p.resolve() for p in folder.iterdir() if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS),
        key=lambda p: natural_sort_key(p.name),
    )


def output_path_for(folder: Path) -> Path:
    return OUTPUT_DIR / safe_filename(folder.name)


def read_category_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or not isinstance(data.get("signs"), list):
        raise ValueError("Expected an object with a 'signs' list.")
    return data


def write_json_safely(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
        file.write("\n")
    temp_path.replace(path)


def build_category(folder: Path, pages: list[Path], results: list, existing: dict | None):
    """Combine the page results (and an earlier JSON of this folder, if any) into one category JSON."""
    first = results[0] if results else None
    old = existing or {}
    # Signs already saved are kept with their own fields; an old "source" field is dropped.
    signs = [
        {k: v for k, v in s.items() if k != "source"} if isinstance(s, dict) else s
        for s in old.get("signs", [])
    ]
    # Older files had "secondary_words": [] : give them the new shape.
    for s in signs:
        if isinstance(s, dict) and s.get("secondary_words") in (None, []):
            s["secondary_words"] = empty_secondary()

    # Same English AND same Nepali = duplicate. (Same English alone is allowed: two signs can share it.)
    seen = {(normalize_word(s.get("primary_english")), normalize_word(s.get("primary_nepali"))) for s in signs}
    next_number = max((int(s.get("sign_number", 0) or 0) for s in signs), default=0) + 1
    duplicates = 0
    for page, result in zip(pages, results):
        for sign in result.signs:
            key = (normalize_word(sign["english"]), normalize_word(sign["nepali"]))
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            signs.append({
                "sign_number": next_number,
                "primary_english": sign["english"],
                "primary_nepali": sign["nepali"],
                "secondary_words": empty_secondary(),
            })
            next_number += 1

    # A saved category name is kept as it is (it may have been corrected by hand);
    # the title read from the first page is used only when none was saved yet.
    data = {
        "category": old.get("category") or (first.title if first and first.title else ""),
        "category_nepali": old.get("category_nepali") or (first.title_nepali if first and first.title_nepali else ""),
        "signs": signs,
    }
    return data, duplicates


def configure_tesseract(parent) -> bool:
    executable = shutil.which("tesseract") or next((str(p) for p in TESSERACT_CANDIDATES if p.is_file()), None)
    if not executable:
        QMessageBox.information(
            parent,
            "Install Tesseract OCR first",
            "Tesseract is a separate free Windows program.\n\n"
            "1. Download the 64-bit installer from:\n   https://github.com/UB-Mannheim/tesseract/wiki\n"
            "2. During installation, under 'Additional language data', tick Nepali.\n"
            "3. Keep the default folder: C:\\Program Files\\Tesseract-OCR\\\n\n"
            "If it is already installed somewhere else, locate tesseract.exe next.",
        )
        executable, _ = QFileDialog.getOpenFileName(parent, "Locate tesseract.exe (Cancel to quit)", "", "tesseract.exe (tesseract.exe)")
        if not executable:
            return False

    pytesseract.pytesseract.tesseract_cmd = executable
    try:
        pytesseract.get_tesseract_version()
        languages = set(pytesseract.get_languages(config=""))
    except Exception as exc:
        QMessageBox.critical(parent, "Could not start Tesseract", f"{executable}\n\n{exc}")
        return False
    missing = {"eng", "nep"} - languages
    if missing:
        QMessageBox.critical(
            parent,
            "Tesseract language missing",
            f"Missing language data: {', '.join(sorted(missing))}\n\n"
            "Run the Tesseract installer again, choose Modify, and tick the missing language.",
        )
        return False
    return True


# ============================================================
# BACKGROUND READER
# ============================================================
class FolderReader(QThread):
    progress = pyqtSignal(int, int, str)  # pages done, total, last page name
    done = pyqtSignal(object)             # list of PageResult, in page order

    def __init__(self, folder: Path, pages: list[Path]):
        super().__init__()
        self.folder = folder
        self.pages = pages
        self.stopped = False

    def read_one(self, index: int):
        page = self.pages[index]
        try:
            return page_reader.read_page(page, folder_name=self.folder.name if index == 0 else None)
        except Exception as exc:
            return page_reader.PageResult(problems=[f"[{page.name}] could not be read: {exc}"])

    def run(self):
        results = [None] * len(self.pages)
        finished = 0
        with ThreadPoolExecutor(max_workers=PAGE_WORKERS) as pool:
            jobs = {pool.submit(self.read_one, i): i for i in range(len(self.pages))}
            for job in as_completed(jobs):
                if self.stopped:
                    for other in jobs:
                        other.cancel()
                    return
                index = jobs[job]
                results[index] = job.result()
                finished += 1
                self.progress.emit(finished, len(self.pages), self.pages[index].name)
        if not self.stopped:
            self.done.emit(results)


# ============================================================
# WINDOW
# ============================================================
def big_label(text: str, size: int, bold=True) -> QLabel:
    label = QLabel(text)
    font = QFont("Segoe UI", size)
    font.setBold(bold)
    label.setFont(font)
    label.setAlignment(Qt.AlignCenter)
    label.setWordWrap(True)
    return label


class ExtractorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NSL Dictionary Extractor")
        self.resize(1400, 880)

        folders = list_collections()
        self.current_folder: Path | None = folders[0] if folders else None
        self.last_message = ""
        self.reader: FolderReader | None = None
        self.old_readers: list[FolderReader] = []
        self.reset_folder_state()

        # Refits the page image after the window is resized.
        self.overlay_timer = QTimer(self)
        self.overlay_timer.setSingleShot(True)
        self.overlay_timer.setInterval(200)
        self.overlay_timer.timeout.connect(self.redraw_page)
        # Checks the JSON shortly after it is edited.
        self.json_check_timer = QTimer(self)
        self.json_check_timer.setSingleShot(True)
        self.json_check_timer.setInterval(600)
        self.json_check_timer.timeout.connect(self.check_json)

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.prompt_page = self.build_prompt_page()
        self.progress_page = self.build_progress_page()
        self.review_page = self.build_review_page()
        for page in (self.prompt_page, self.progress_page, self.review_page):
            self.stack.addWidget(page)

        self.show_prompt()

    # --------------------------------------------------------
    # STATE
    # --------------------------------------------------------
    def reset_folder_state(self):
        """Forget everything about the folder that was just handled."""
        self.pages: list[Path] = []
        self.results: list = []
        self.page_index = 0
        self.zoom = 1.0
        self.display_image = None

    def folder_after(self, folder: Path | None, step: int = 1) -> Path | None:
        folders = list_collections()
        if not folders:
            return folder
        if folder in folders:
            return folders[(folders.index(folder) + step) % len(folders)]
        return folders[0]

    # --------------------------------------------------------
    # 1. FOLDER SCREEN
    # --------------------------------------------------------
    def build_prompt_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addStretch(1)
        layout.addWidget(big_label("NSL DICTIONARY EXTRACTOR", 15))
        self.prompt_message = big_label("", 10, bold=False)
        self.prompt_message.setStyleSheet("color: #1a7f37;")
        layout.addWidget(self.prompt_message)
        layout.addSpacing(20)
        self.prompt_position = big_label("", 10, bold=False)
        layout.addWidget(self.prompt_position)
        self.prompt_folder = big_label("", 24)
        layout.addWidget(self.prompt_folder)
        self.prompt_status = big_label("", 10, bold=False)
        self.prompt_status.setStyleSheet("color: #555555;")
        layout.addWidget(self.prompt_status)
        layout.addSpacing(10)

        # ◀ Previous folder   [ Start this folder ]   Next folder ▶
        row = QHBoxLayout()
        row.addStretch(1)
        self.previous_button = QPushButton("◀ Previous folder")
        self.ok_button = QPushButton("Start this folder")
        self.next_button = QPushButton("Next folder ▶")
        for button in (self.previous_button, self.next_button):
            button.setFixedSize(130, 34)
        self.ok_button.setMinimumSize(230, 48)
        self.ok_button.setStyleSheet(
            "QPushButton { background: #1f6feb; color: white; border: none; border-radius: 6px;"
            " font-size: 13pt; font-weight: bold; padding: 6px 24px; }"
            "QPushButton:hover { background: #1858c4; }"
            "QPushButton:disabled { background: #a9c1ea; }"
        )
        self.previous_button.clicked.connect(lambda: self.move_folder(-1))
        self.ok_button.clicked.connect(self.start_folder)
        self.next_button.clicked.connect(lambda: self.move_folder(1))
        row.addWidget(self.previous_button, 0, Qt.AlignVCenter)
        row.addSpacing(16)
        row.addWidget(self.ok_button)
        row.addSpacing(16)
        row.addWidget(self.next_button, 0, Qt.AlignVCenter)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addSpacing(14)

        # Below: Search (and Exit)
        row2 = QHBoxLayout()
        row2.addStretch(1)
        search_button = QPushButton("Search folder")
        exit_button = QPushButton("Exit")
        for button, action in ((search_button, self.search_folder), (exit_button, self.close)):
            button.setFixedSize(130, 34)
            button.clicked.connect(action)
            row2.addWidget(button)
        row2.addStretch(1)
        layout.addLayout(row2)
        layout.addStretch(2)
        return page

    def show_prompt(self):
        folders = list_collections()
        if self.current_folder is not None and not self.current_folder.is_dir():
            self.current_folder = folders[0] if folders else None
        folder = self.current_folder

        self.prompt_message.setText(self.last_message)
        if folder is None:
            self.prompt_position.setText("")
            self.prompt_folder.setText("No folders found")
            self.prompt_status.setText(f"Put one folder per category inside:\n{COLLECTIONS_DIR}\nor use Search.")
        else:
            in_list = folder in folders
            self.prompt_position.setText(f"Folder {folders.index(folder) + 1} of {len(folders)}" if in_list else "Folder chosen with Search")
            self.prompt_folder.setText(folder.name)
            self.prompt_status.setText(self.folder_status(folder))
        self.ok_button.setEnabled(folder is not None)
        self.next_button.setEnabled(bool(folders))
        self.previous_button.setEnabled(bool(folders))
        self.stack.setCurrentWidget(self.prompt_page)
        self.ok_button.setFocus()

    def folder_status(self, folder: Path) -> str:
        try:
            images = list_images(folder)
        except OSError as exc:
            return f"Could not open this folder: {exc}"
        lines = [f"{len(images)} page image(s).", ""]  # the empty line keeps the spacing
        output = output_path_for(folder)
        if output.exists():
            try:
                count = len(read_category_json(output)["signs"])
                lines.append(f"Already extracted: {count} sign(s) in {output.name}. Doing it again keeps them and adds new ones.")
            except Exception:
                lines.append(f"Warning: {output.name} exists but could not be read.")
        else:
            lines.append("Not extracted yet.")
        return "\n".join(lines)

    def move_folder(self, step: int):
        """step = 1 for the next folder, -1 for the previous one."""
        self.last_message = ""
        self.current_folder = self.folder_after(self.current_folder, step)
        self.show_prompt()

    def search_folder(self):
        start = str(COLLECTIONS_DIR if COLLECTIONS_DIR.is_dir() else BASE_DIR)
        selected = QFileDialog.getExistingDirectory(self, "Choose a folder", start)
        if selected:
            self.last_message = ""
            self.current_folder = Path(selected).resolve()
            self.show_prompt()

    # --------------------------------------------------------
    # 2. READING
    # --------------------------------------------------------
    def build_progress_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addStretch(1)
        self.progress_title = big_label("", 16)
        layout.addWidget(self.progress_title)
        self.progress_label = big_label("", 11, bold=False)
        layout.addWidget(self.progress_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(520)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.progress_bar)
        row.addStretch(1)
        layout.addLayout(row)
        stop = QPushButton("Stop")
        stop.setFixedWidth(140)
        stop.clicked.connect(self.stop_reading)
        row2 = QHBoxLayout()
        row2.addStretch(1)
        row2.addWidget(stop)
        row2.addStretch(1)
        layout.addSpacing(20)
        layout.addLayout(row2)
        layout.addStretch(2)
        return page

    def start_folder(self):
        folder = self.current_folder
        if folder is None:
            return
        pages = list_images(folder)
        if not pages:
            QMessageBox.warning(self, "No images", f"No page images were found in:\n{folder}")
            return

        self.reset_folder_state()
        self.last_message = ""
        self.pages = pages
        self.progress_title.setText(f"Reading: {folder.name}")
        self.progress_label.setText(f"0 of {len(pages)} pages read…")
        self.progress_bar.setRange(0, len(pages))
        self.progress_bar.setValue(0)
        self.stack.setCurrentWidget(self.progress_page)

        self.reader = FolderReader(folder, pages)
        self.reader.progress.connect(self.on_progress)
        self.reader.done.connect(self.on_reading_done)
        self.reader.start()

    def on_progress(self, finished: int, total: int, name: str):
        if self.sender() is not self.reader:
            return
        self.progress_bar.setValue(finished)
        self.progress_label.setText(f"{finished} of {total} pages read (last: {name})")

    def stop_reading(self):
        if QMessageBox.question(self, "Stop?", "Stop reading this folder? Nothing from it will be saved.") != QMessageBox.Yes:
            return
        self.forget_reader()
        self.reset_folder_state()
        self.show_prompt()

    def forget_reader(self):
        if self.reader is not None:
            self.reader.stopped = True
            self.old_readers.append(self.reader)
            self.reader.finished.connect(lambda r=self.reader: self.old_readers.remove(r) if r in self.old_readers else None)
            self.reader = None

    def on_reading_done(self, results: list):
        if self.sender() is not self.reader:
            return
        self.reader = None
        self.results = results
        folder = self.current_folder

        existing = None
        output = output_path_for(folder)
        if output.exists():
            try:
                existing = read_category_json(output)
            except Exception as exc:
                QMessageBox.critical(self, "Existing JSON is broken", f"{output}\n\n{exc}\n\nFix or remove it, then try again.")
                self.reset_folder_state()
                self.show_prompt()
                return

        data, duplicates = build_category(folder, self.pages, results, existing)
        problems = [p for r in results for p in r.problems]
        if duplicates:
            problems.insert(0, f"{duplicates} duplicate sign(s) skipped (same English and Nepali as one already listed).")
        if not data["category"]:
            problems.insert(0, "Title not found on the first page: \"category\" is left empty. Fill it in.")
        self.show_review(data, problems, existing)

    # --------------------------------------------------------
    # 3. REVIEW
    # --------------------------------------------------------
    def build_review_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        # Top: file name and title on the left, sign counts in a box on the right.
        header_row = QHBoxLayout()
        self.review_header = QLabel()
        self.review_header.setFont(QFont("Segoe UI", 12, QFont.Bold))
        self.review_header.setWordWrap(True)
        header_row.addWidget(self.review_header, 1)
        self.review_counts = QLabel()
        self.review_counts.setFont(QFont("Segoe UI", 15, QFont.Bold))
        self.review_counts.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.review_counts.setStyleSheet(
            "border: 2px solid #444444; border-radius: 6px; padding: 6px 14px; background: #ffffff;"
        )
        self.duplicate_note = QLabel()
        self.duplicate_note.setFont(QFont("Segoe UI", 10))
        self.duplicate_note.setAlignment(Qt.AlignRight)
        self.duplicate_note.setStyleSheet("color: #b35900;")
        counts_column = QVBoxLayout()
        counts_column.addWidget(self.review_counts, 0, Qt.AlignRight)
        counts_column.addWidget(self.duplicate_note, 0, Qt.AlignRight)
        header_row.addLayout(counts_column)
        layout.addLayout(header_row)

        splitter = QSplitter(Qt.Horizontal)

        # Left: page viewer
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        # Top: page name and zoom
        top_bar = QHBoxLayout()
        self.page_label = QLabel()
        self.page_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        top_bar.addWidget(self.page_label)
        top_bar.addStretch(1)
        zoom_out = QPushButton("−")
        zoom_fit = QPushButton("Fit")
        zoom_in = QPushButton("+")
        zoom_out.clicked.connect(lambda: self.set_zoom(self.zoom / 1.25))
        zoom_fit.clicked.connect(lambda: self.set_zoom(1.0))
        zoom_in.clicked.connect(lambda: self.set_zoom(self.zoom * 1.25))
        for widget in (zoom_out, zoom_fit, zoom_in):
            widget.setFixedWidth(44)
            top_bar.addWidget(widget)
        left_layout.addLayout(top_bar)

        # Middle: ◀  page image  ▶
        viewer = QHBoxLayout()
        self.prev_page_button = QPushButton("◀")
        self.next_page_button = QPushButton("▶")
        for button in (self.prev_page_button, self.next_page_button):
            button.setFixedWidth(40)
            button.setSizePolicy(button.sizePolicy().horizontalPolicy(), QSizePolicy.Expanding)
            button.setFont(QFont("Segoe UI", 14))
        self.prev_page_button.clicked.connect(lambda: self.change_page(-1))
        self.next_page_button.clicked.connect(lambda: self.change_page(1))
        self.page_scroll = QScrollArea()
        self.page_scroll.setAlignment(Qt.AlignCenter)
        self.page_view = QLabel()
        self.page_view.setAlignment(Qt.AlignCenter)
        self.page_scroll.setWidget(self.page_view)
        self.page_scroll.setWidgetResizable(False)
        viewer.addWidget(self.prev_page_button)
        viewer.addWidget(self.page_scroll, 1)
        viewer.addWidget(self.next_page_button)
        left_layout.addLayout(viewer, 1)
        splitter.addWidget(left)

        # Right: JSON editor + things to check
        right = QSplitter(Qt.Vertical)
        json_box = QWidget()
        json_layout = QVBoxLayout(json_box)
        json_layout.setContentsMargins(0, 0, 0, 0)
        json_layout.addWidget(QLabel("JSON to save (editable)"))
        self.json_editor = QPlainTextEdit()
        self.json_editor.setFont(QFont("Consolas", 11))
        self.json_editor.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.json_editor.textChanged.connect(self.json_check_timer.start)
        json_layout.addWidget(self.json_editor)
        self.json_status = QLabel()
        json_layout.addWidget(self.json_status)
        right.addWidget(json_box)

        problems_box = QWidget()
        problems_layout = QVBoxLayout(problems_box)
        problems_layout.setContentsMargins(0, 0, 0, 0)
        problems_layout.addWidget(QLabel("Check these (text that was not turned into a sign, boxes with nothing read)"))
        self.problems_view = QPlainTextEdit()
        self.problems_view.setReadOnly(True)
        self.problems_view.setStyleSheet("color: #666666;")
        problems_layout.addWidget(self.problems_view)
        right.addWidget(problems_box)
        right.setSizes([620, 200])
        splitter.addWidget(right)
        splitter.setSizes([700, 700])
        layout.addWidget(splitter, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        discard = QPushButton("Discard")
        save = QPushButton("OK — save")
        for button in (discard, save):
            button.setMinimumSize(140, 38)
            buttons.addWidget(button)
        discard.clicked.connect(self.discard_review)
        save.clicked.connect(self.save_review)
        layout.addLayout(buttons)
        return page

    def show_review(self, data: dict, problems: list[str], existing: dict | None):
        new_count = len(data["signs"]) - (len(existing["signs"]) if existing else 0)
        title = data.get("category", "")
        if data.get("category_nepali"):
            title += f"  ({data['category_nepali']})"
        self.review_header.setText(f"File name: {self.current_folder.name}\nTitle: {title}")
        counts = f"{new_count} new sign(s) from {len(self.pages)} page(s)"
        if existing:
            counts += f", {len(existing['signs'])} kept from before"
        self.review_counts.setText(counts)

        # New signs are compared with the saved ones only by their exact words, so a
        # differently spelled copy of an earlier sign can still be among them.
        new_signs = data["signs"][len(existing["signs"]):] if existing else []
        if new_signs:
            first, last = new_signs[0].get("sign_number"), new_signs[-1].get("sign_number")
            numbers = f"{first}" if first == last else f"{first} to {last}"
            self.duplicate_note.setText(
                "Some of the added signs might be duplicates.\n"
                f"Manually check sign number {numbers} with previous signs before clicking save."
            )
        self.duplicate_note.setVisible(bool(new_signs))

        self.json_editor.blockSignals(True)
        self.json_editor.setPlainText(json.dumps(data, ensure_ascii=False, indent=4))
        self.json_editor.blockSignals(False)
        self.json_status.setText("")
        self.problems_view.setPlainText("\n".join(problems) or "(nothing)")
        self.page_index = 0
        self.zoom = 1.0
        self.stack.setCurrentWidget(self.review_page)
        QTimer.singleShot(0, self.load_page)

    def change_page(self, step: int):
        new_index = self.page_index + step
        if 0 <= new_index < len(self.pages):
            self.page_index = new_index
            self.load_page()

    def set_zoom(self, zoom: float):
        self.zoom = max(0.3, min(zoom, 5.0))
        self.redraw_page()

    def load_page(self):
        if not self.pages:
            return
        path = self.pages[self.page_index]
        self.page_label.setText(f"  Page {self.page_index + 1} of {len(self.pages)}: {path.name}  ")
        self.prev_page_button.setEnabled(self.page_index > 0)
        self.next_page_button.setEnabled(self.page_index < len(self.pages) - 1)

        reader = QImageReader(str(path))
        reader.setAutoTransform(True)  # apply the phone's rotation, same as the reader did
        image = reader.read()
        if image.isNull():
            self.display_image = None
            self.page_view.setText(f"Could not open {path.name}")
            return
        if image.width() > DISPLAY_MAX_WIDTH:
            image = image.scaledToWidth(DISPLAY_MAX_WIDTH, Qt.SmoothTransformation)
        self.display_image = image
        self.redraw_page()

    def check_json(self):
        """Show a warning under the editor while the JSON has a mistake."""
        try:
            data = json.loads(self.json_editor.toPlainText())
            ok = isinstance(data, dict) and isinstance(data.get("signs"), list)
            self.json_status.setText("" if ok else "⚠ JSON must be an object with a \"signs\" list.")
        except json.JSONDecodeError as exc:
            self.json_status.setText(f"⚠ JSON error at line {exc.lineno}, column {exc.colno}: {exc.msg}")

    def redraw_page(self):
        if self.display_image is None or self.stack.currentWidget() is not self.review_page:
            return
        fit_width = max(200, self.page_scroll.viewport().width() - 20)
        shown = QPixmap.fromImage(self.display_image).scaledToWidth(int(fit_width * self.zoom), Qt.SmoothTransformation)
        self.page_view.setPixmap(shown)
        self.page_view.resize(shown.size())

    def save_review(self):
        try:
            data = json.loads(self.json_editor.toPlainText())
        except json.JSONDecodeError as exc:
            QMessageBox.critical(self, "JSON has a mistake", f"Line {exc.lineno}, column {exc.colno}: {exc.msg}\n\nFix it, then click OK again.")
            return
        if not isinstance(data, dict) or not isinstance(data.get("signs"), list):
            QMessageBox.critical(self, "JSON has a mistake", "The JSON must be an object with a \"signs\" list.")
            return

        if not all(isinstance(s, dict) for s in data["signs"]):
            QMessageBox.critical(self, "JSON has a mistake", "Every item in \"signs\" must be an object { … }.")
            return

        # Renumber 1, 2, 3… (signs may have been deleted while reviewing).
        renumbered = False
        for number, sign in enumerate(data["signs"], start=1):
            renumbered = renumbered or sign.get("sign_number") != number
            sign["sign_number"] = number
        if renumbered:  # show the new numbers, so the messages below match what is on screen
            scroll = self.json_editor.verticalScrollBar().value()
            self.json_editor.setPlainText(json.dumps(data, ensure_ascii=False, indent=4))
            self.json_editor.verticalScrollBar().setValue(scroll)

        bad_secondary = [
            f"Sign {s['sign_number']} ({s.get('primary_english', '')}): {problem}"
            for s in data["signs"] if (problem := secondary_problem(s))
        ]
        if bad_secondary:
            QMessageBox.critical(
                self,
                "secondary_words has a mistake",
                "\n".join(bad_secondary[:10]) + ("\n…" if len(bad_secondary) > 10 else "")
                + '\n\nEach sign needs:\n"secondary_words": { "english": [], "nepali": [], "roman": [] }',
            )
            return

        incomplete = [
            str(s["sign_number"]) for s in data["signs"]
            if not str(s.get("primary_english", "")).strip() or not str(s.get("primary_nepali", "")).strip()
        ]
        if incomplete and QMessageBox.question(
            self,
            "Some signs are incomplete",
            f"Sign(s) {', '.join(incomplete[:15])}{'…' if len(incomplete) > 15 else ''} are missing English or Nepali.\n\nSave anyway?",
        ) != QMessageBox.Yes:
            return

        folder = self.current_folder
        output = output_path_for(folder)
        write_json_safely(output, data)
        self.last_message = f"Saved “{data.get('category', folder.name)}”: {len(data['signs'])} sign(s)  →  {output.name}"
        self.reset_folder_state()
        self.page_view.clear()
        self.current_folder = self.folder_after(folder)
        self.show_prompt()

    def discard_review(self):
        if QMessageBox.question(self, "Discard?", "Discard everything read from this folder? Nothing will be saved.") != QMessageBox.Yes:
            return
        self.reset_folder_state()
        self.page_view.clear()
        self.show_prompt()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.stack.currentWidget() is self.review_page:
            self.overlay_timer.start()

    def closeEvent(self, event):
        running = [r for r in [self.reader, *self.old_readers] if r is not None and r.isRunning()]
        if running:
            if QMessageBox.question(self, "Exit?", "Pages are still being read. Stop and exit?") != QMessageBox.Yes:
                event.ignore()
                return
            self.forget_reader()
            QApplication.setOverrideCursor(Qt.WaitCursor)
            for reader in running:
                reader.stopped = True
                reader.wait()  # let the page being read finish, so nothing is left running
            QApplication.restoreOverrideCursor()
        event.accept()


def main():
    app = QApplication(sys.argv)
    COLLECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    window = ExtractorWindow()
    if not configure_tesseract(window):
        return
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
