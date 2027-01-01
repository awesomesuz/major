"""
NSL Dictionary Modifier (PyQt5)

Works on the category files in final_dictionary/. The first screen has four options:

  1. Assign sign tags: every sign without a "sign_id" gets the next free one
     (NSL-0001, NSL-0002, ...). Tags that are already there are never changed.
  2. Write meanings: shows the signs one by one, with a box for the English and
     one for the Nepali meaning ("meaning_english", "meaning_nepali"). "Edit words"
     corrects the words of the sign, and can link it to another sign that is made
     with the same hand movement ("same_sign_as").
  3. Move signs: moves the ticked signs from one category to another or to a new one.
  4. Add a sign: for signs that are not in the dictionary yet.

So that merger.py does not add a sign again after it was moved or corrected, a
category lists the files its signs were moved to ("signs_moved_to"), and a sign
remembers its main words from before ("earlier_words").

The previous version of every changed file is kept next to it as .bak.

Run:  python dictionary/modify_dictionary.py
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QKeySequence
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QShortcut,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import merger
from merger import EARLIER_KEY, MOVED_KEY, load_dictionary, normalize_word, word_pair

MISC_FILE = "miscellaneous.json"
UNCATEGORIZED_FILE = "uncategorized_signs.json"
UNCATEGORIZED = "Uncategorized signs"
TAG_PATTERN = re.compile(r"NSL-(\d{4,})")
SIGN_KEYS = ("sign_id", "same_sign_as", "sign_number", "primary_english", "primary_nepali",
             "meaning_english", "meaning_nepali", "secondary_words")
OTHER_WORDS = (("english", "Other English words"), ("nepali", "Other Nepali words"),
               ("roman", "Nepali in English letters"))


# ============================================================
# DICTIONARY FILES
# ============================================================
def category_files() -> list[Path]:
    return sorted(merger.FINAL_DIR.glob("*.json"), key=lambda p: p.name.casefold())


def read_all() -> list[tuple[Path, dict]]:
    """Every category file. Stops at a file that can't be read, so that nothing is
    decided (such as the next free tag) without knowing all the signs."""
    result = []
    for path in category_files():
        try:
            result.append((path, load_dictionary(path)))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path.name} can't be read:\n{exc}") from exc
    return result


def save(path: Path, data: dict):
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    merger.save_json_safely(path, data)


def ordered(sign: dict) -> dict:
    """The same sign with its fields in the usual order."""
    result = {key: sign[key] for key in SIGN_KEYS if key in sign}
    result.update((key, value) for key, value in sign.items() if key not in result)
    return result


def sign_key(sign: dict) -> tuple:
    """Finds the same sign again after its file was read again."""
    return (sign.get("sign_number"), *word_pair(sign))


def find_sign(path: Path, data: dict, sign: dict) -> int:
    for k, current in enumerate(data["signs"]):
        if sign_key(current) == sign_key(sign):
            return k
    raise ValueError(f"“{sign_name(sign)}” is not in {path.name} any more. Go back to the menu and open this again.")


def sign_name(sign: dict) -> str:
    return "  —  ".join(w for w in (text_of(sign, "primary_english"), text_of(sign, "primary_nepali")) if w)


def other_words(sign: dict) -> list[str]:
    return [word for group in (sign.get("secondary_words") or {}).values() for word in group]


def matches(sign: dict, query: str) -> bool:
    words = (sign.get("sign_id"), sign.get("primary_english"), sign.get("primary_nepali"), *other_words(sign))
    return any(query in normalize_word(word) for word in words)


def category_name(path: Path, data: dict) -> str:
    return str(data.get("category") or path.stem)


def next_sign_number(data: dict) -> int:
    return max((int(s.get("sign_number") or 0) for s in data["signs"]), default=0) + 1


def text_of(sign: dict, key: str) -> str:
    return str(sign.get(key) or "").strip()


# ============================================================
# 1. TAGS
# ============================================================
def make_tag(number: int) -> str:
    return f"NSL-{number:04d}"


def check_tags(files: list[tuple[Path, dict]]) -> tuple[int, int, list[str]]:
    """(signs without a tag, next free number, problems with the tags that are there)"""
    missing, highest = 0, 0
    links = []
    owners: dict[str, list[str]] = {}
    problems = []
    for path, data in files:
        for sign in data["signs"]:
            tag = sign.get("sign_id")
            where = f"{sign_name(sign)}  ({path.name})"
            if text_of(sign, "same_sign_as"):
                links.append((text_of(sign, "same_sign_as"), where))
            if tag is None or (isinstance(tag, str) and not tag.strip()):
                missing += 1
                continue
            match = TAG_PATTERN.fullmatch(tag) if isinstance(tag, str) else None
            if not match or make_tag(int(match[1])) != tag:
                problems.append(f"“{tag}” does not look like a tag:  {where}")
                continue
            highest = max(highest, int(match[1]))
            owners.setdefault(tag, []).append(where)
    for tag, signs in owners.items():
        if len(signs) > 1:
            problems.append(f"{tag} is used {len(signs)} times:  " + ";  ".join(signs))
    problems += [f"same_sign_as {tag}, but no sign has that tag:  {where}" for tag, where in links if tag not in owners]
    return missing, highest + 1, problems


def assign_tags() -> int:
    """Gives every sign without a tag the next free one. Returns how many were given."""
    files = read_all()
    _missing, number, _problems = check_tags(files)
    first = number
    for path, data in files:
        changed = False
        for k, sign in enumerate(data["signs"]):
            tag = sign.get("sign_id")
            if tag is None or (isinstance(tag, str) and not tag.strip()):
                data["signs"][k] = ordered({**sign, "sign_id": make_tag(number)})
                number += 1
                changed = True
        if changed:
            save(path, data)
    return number - first


# ============================================================
# 2. MEANINGS AND WORDS
# ============================================================
def save_meaning(path: Path, sign: dict, english: str, nepali: str) -> dict:
    """Writes the meanings into the sign's file (read again first, so changes made to the
    file somewhere else are kept). Returns the sign as saved."""
    data = load_dictionary(path)
    k = find_sign(path, data, sign)
    data["signs"][k] = ordered({**data["signs"][k], "meaning_english": english, "meaning_nepali": nepali})
    save(path, data)
    return data["signs"][k]


def check_not_there(path: Path, data: dict, sign: dict, skip: int | None = None):
    for k, current in enumerate(data["signs"]):
        if k != skip and word_pair(current) == word_pair(sign):
            raise ValueError(f"“{sign_name(sign)}” is already in {path.name}.")


def check_link(sign: dict, tag: str) -> str:
    """The tag to save as same_sign_as. Linked signs always point straight to one sign."""
    signs = {s["sign_id"]: s for _path, data in read_all() for s in data["signs"] if text_of(s, "sign_id")}
    if tag not in signs:
        raise ValueError(f"No sign has the tag {tag}.")
    tag = text_of(signs[tag], "same_sign_as") or tag
    own = text_of(sign, "sign_id")
    if own and tag == own:
        raise ValueError("These two signs are already linked, or it is the same one.")
    linked = [sign_name(s) for s in signs.values() if own and s.get("same_sign_as") == own]
    if linked:
        raise ValueError(f"Other signs are linked to this one ({', '.join(linked[:5])}).\n\n"
                         f"Open {sign_name(signs[tag])} and link that one to {own} instead.")
    return tag


def save_words(path: Path, sign: dict, words: dict) -> dict:
    """Writes the corrected words (primary_english, primary_nepali, secondary_words,
    same_sign_as) into the sign's file. Returns the sign as saved."""
    if not words["primary_english"] and not words["primary_nepali"]:
        raise ValueError("The sign needs an English or a Nepali word.")
    link = check_link(sign, words["same_sign_as"]) if words["same_sign_as"] else ""
    data = load_dictionary(path)
    k = find_sign(path, data, sign)
    old = data["signs"][k]
    new = {**old, **words}
    if link:
        new["same_sign_as"] = link
    else:
        del new["same_sign_as"]
    if word_pair(new) != word_pair(old):
        check_not_there(path, data, new, skip=k)
        before = {"primary_english": old.get("primary_english", ""), "primary_nepali": old.get("primary_nepali", "")}
        earlier = [e for e in old.get(EARLIER_KEY) or [] if word_pair(e) != word_pair(before)]
        new[EARLIER_KEY] = earlier + [before]
    data["signs"][k] = ordered(new)
    save(path, data)
    return data["signs"][k]


# ============================================================
# 3. MOVE SIGNS
# ============================================================
def filename_for(category: str) -> str:
    name = category.strip().casefold().replace("&", " and ")
    return re.sub(r"[^\w\u0900-\u097F]+", "_", name).strip("_") + ".json"


def find_category(category: str) -> Path | None:
    """The file of a category that already exists, by its name or its file name."""
    for path, data in read_all():
        if path.name == filename_for(category) or normalize_word(data.get("category")) == normalize_word(category):
            return path
    return None


def move_signs(source: Path, keys: set[tuple], target: Path | None, category: str = "", category_nepali: str = "") -> Path:
    """Moves signs from one category file to another one, or to a new category if target is None."""
    if target == source:
        raise ValueError("The signs are already in this category.")
    data_from = load_dictionary(source)
    moving = [sign for sign in data_from["signs"] if sign_key(sign) in keys]
    if len(moving) != len(keys):
        raise ValueError(f"{source.name} was changed meanwhile. Go back to the menu and open this again.")

    if target is None:
        target = merger.FINAL_DIR / filename_for(category)
        data_to = {"category": category, "category_nepali": category_nepali, "signs": []}
    else:
        data_to = load_dictionary(target)
    there = {word_pair(sign) for sign in data_to["signs"]}
    double = [sign_name(sign) for sign in moving if word_pair(sign) in there]
    if double:
        raise ValueError(f"Already in {target.name}, untick them first:\n" + "\n".join(double[:15]))

    number = next_sign_number(data_to)
    for k, sign in enumerate(moving):
        data_to["signs"].append({**sign, "sign_number": number + k})

    moved_to = list(data_from.get(MOVED_KEY) or [])
    if target.name not in moved_to:
        moved_to.append(target.name)
    staying = [sign for sign in data_from["signs"] if sign_key(sign) not in keys]
    del data_from["signs"]
    data_from = {**data_from, MOVED_KEY: moved_to, "signs": staying}

    # The signs are written to their new place before they leave the old one, so
    # stopping in between can't lose them.
    save(target, data_to)
    save(source, data_from)
    return target


# ============================================================
# 4. ADD A SIGN
# ============================================================
def add_sign(path: Path, sign: dict) -> dict:
    """Adds a new sign (without a tag) to a category. The file for uncategorized signs is
    made when it is needed the first time."""
    if not text_of(sign, "primary_english") and not text_of(sign, "primary_nepali"):
        raise ValueError("The sign needs an English or a Nepali word.")
    if path.exists():
        data = load_dictionary(path)
    else:
        data = {"category": UNCATEGORIZED, "category_nepali": "", "signs": []}
    check_not_there(path, data, sign)
    sign = {**sign, "sign_number": next_sign_number(data)}
    if text_of(sign, "same_sign_as"):
        sign["same_sign_as"] = check_link(sign, sign["same_sign_as"])
    else:
        sign.pop("same_sign_as", None)
    data["signs"].append(ordered(sign))
    save(path, data)
    return data["signs"][-1]


# ============================================================
# WINDOW
# ============================================================
BLUE_BUTTON = (
    "QPushButton { background: #1f6feb; color: white; border: none; border-radius: 6px;"
    " font-size: 13pt; font-weight: bold; padding: 8px 24px; }"
    "QPushButton:hover { background: #1858c4; }"
    "QPushButton:disabled { background: #a9c1ea; }"
)
MENU_BUTTON = (
    "QPushButton { background: white; color: #1f2328; border: 2px solid #1f6feb; border-radius: 8px;"
    " font-size: 14pt; font-weight: bold; padding: 14px 24px; }"
    "QPushButton:hover { background: #e8f0fe; }"
)


def label(text: str, size: int, bold=False, color: str | None = None, center=False) -> QLabel:
    widget = QLabel(text)
    font = QFont("Nirmala UI", size)
    font.setBold(bold)
    widget.setFont(font)
    widget.setWordWrap(True)
    if color:
        widget.setStyleSheet(f"color: {color};")
    if center:
        widget.setAlignment(Qt.AlignCenter)
    return widget


class SignList(QListWidget):
    """A list where a click anywhere on a row ticks it, not only on the tick box."""

    def __init__(self):
        super().__init__()
        self.state_before = None
        self.itemClicked.connect(self.toggle)

    def mousePressEvent(self, event):
        item = self.itemAt(event.pos())
        self.state_before = item.checkState() if item else None
        super().mousePressEvent(event)

    def toggle(self, item: QListWidgetItem):
        # a click on the tick box itself was already handled by the list
        if item.flags() & Qt.ItemIsUserCheckable and item.checkState() == self.state_before:
            item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)


def sign_list() -> SignList:
    widget = SignList()
    widget.setFont(QFont("Nirmala UI", 12))
    widget.setUniformItemSizes(True)
    widget.setStyleSheet("QListWidget::item { padding: 5px 0px; }"
                         "QListWidget::item:selected { background: #cfe0fc; color: #1f2328; }")
    return widget


class WordForm(QFormLayout):
    """The boxes for the words of a sign, used to edit a sign and to add one."""

    def __init__(self):
        super().__init__()
        self.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setVerticalSpacing(10)
        self.boxes = {}
        rows = [("primary_english", "English word", ""), ("primary_nepali", "Nepali word", "")]
        rows += [(key, title, "separate the words with commas") for key, title in OTHER_WORDS]
        rows += [("same_sign_as", "Same sign as", "same hand movement: type a word or tag")]
        for key, title, hint in rows:
            box = QLineEdit(placeholderText=hint)
            box.setFont(QFont("Nirmala UI", 13))
            box.setMinimumHeight(34)
            self.addRow(label(title, 11, bold=key.startswith("primary")), box)
            self.boxes[key] = box

    def fill(self, sign: dict):
        for key in ("primary_english", "primary_nepali", "same_sign_as"):
            self.boxes[key].setText(text_of(sign, key))
        for key, _title in OTHER_WORDS:
            self.boxes[key].setText(", ".join((sign.get("secondary_words") or {}).get(key) or []))
        choices = []
        for path, data in read_all():
            for other in data["signs"]:
                if text_of(other, "sign_id") and other["sign_id"] != sign.get("sign_id"):
                    choices.append(f"{other['sign_id']}   {sign_name(other)}   ({category_name(path, data)})")
                    if other["sign_id"] == text_of(sign, "same_sign_as"):
                        self.boxes["same_sign_as"].setText(choices[-1])
        completer = QCompleter(choices, self)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        completer.setFilterMode(Qt.MatchContains)
        completer.popup().setFont(QFont("Nirmala UI", 11))
        self.boxes["same_sign_as"].setCompleter(completer)
        self.boxes["same_sign_as"].setEnabled(bool(choices))
        if not choices:
            self.boxes["same_sign_as"].setPlaceholderText("assign the sign tags first (option 1)")

    def words(self) -> dict:
        def clean(key):
            return " ".join(self.boxes[key].text().split())

        link = clean("same_sign_as")
        tag = re.match(r"NSL-\d+", link, re.IGNORECASE)
        if link and not tag:
            raise ValueError("“Same sign as” needs a tag. Type a word and pick the sign from the list.")
        others = {}
        for key, _title in OTHER_WORDS:
            words = (" ".join(w.split()) for w in self.boxes[key].text().split(","))
            others[key] = list(dict.fromkeys(w for w in words if w))
        return {"primary_english": clean("primary_english"), "primary_nepali": clean("primary_nepali"),
                "secondary_words": others, "same_sign_as": tag[0].upper() if tag else ""}


class EditDialog(QDialog):
    def __init__(self, parent, path: Path, category: str, sign: dict):
        super().__init__(parent)
        self.setWindowTitle("Edit words")
        self.setMinimumWidth(720)
        self.path, self.sign, self.saved = path, sign, None
        layout = QVBoxLayout(self)
        layout.addWidget(label(f"{sign.get('sign_id') or 'no tag yet'}   ·   {category}", 11, color="#555555"))
        self.form = WordForm()
        self.form.fill(sign)
        layout.addLayout(self.form)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        try:
            self.saved = save_words(self.path, self.sign, self.form.words())
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Not saved", str(exc))
            return
        super().accept()


class MeaningPage(QWidget):
    NO_ENGLISH, NO_NEPALI, ALL = "No English meaning", "No Nepali meaning", "All signs"

    def __init__(self, go_back):
        super().__init__()
        self.current: QListWidgetItem | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 16)

        head = QHBoxLayout()
        back = QPushButton("◀ Menu")
        back.setFixedSize(100, 34)
        back.clicked.connect(lambda: self.save_current() and go_back())
        head.addWidget(back)
        head.addWidget(label("Write meanings", 16, bold=True), 1)
        self.progress = QProgressBar()
        self.progress.setFormat("%v of %m have an English meaning")
        self.progress.setMinimumWidth(380)
        self.progress.setAlignment(Qt.AlignCenter)
        head.addWidget(self.progress)
        layout.addLayout(head)

        splitter = QSplitter()
        layout.addWidget(splitter, 1)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 6, 8, 0)
        self.category_box = QComboBox()
        self.show_box = QComboBox()
        self.show_box.addItems([self.NO_ENGLISH, self.NO_NEPALI, self.ALL])
        self.search = QLineEdit(placeholderText="Search signs…")
        for widget in (self.category_box, self.show_box, self.search):
            widget.setMinimumHeight(30)
            left_layout.addWidget(widget)
        self.list = sign_list()
        left_layout.addWidget(self.list, 1)
        splitter.addWidget(left)

        right = QWidget()
        form = QVBoxLayout(right)
        form.setContentsMargins(16, 6, 0, 0)
        self.where = label("", 11, color="#555555")
        self.words = label("", 24, bold=True)
        self.others = label("", 12, color="#555555")
        for widget in (self.where, self.words, self.others):
            widget.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.edit_button = QPushButton("✎ Edit words")
        self.edit_button.setFixedSize(130, 34)
        self.edit_button.clicked.connect(self.edit_words)
        row = QHBoxLayout()
        row.addWidget(self.where, 1)
        row.addWidget(self.edit_button)
        form.addLayout(row)
        form.addWidget(self.words)
        form.addWidget(self.others)
        form.addSpacing(10)
        self.boxes = {}
        for key, title in (("meaning_english", "English meaning"), ("meaning_nepali", "Nepali meaning (can stay empty)")):
            form.addWidget(label(title, 12, bold=True))
            box = QPlainTextEdit()
            box.setFont(QFont("Nirmala UI", 14))
            box.setTabChangesFocus(True)
            form.addWidget(box, 1)
            self.boxes[key] = box
        row = QHBoxLayout()
        self.message = label("", 11, color="#1a7f37")
        row.addWidget(self.message, 1)
        self.previous_button = QPushButton("◀ Previous")
        self.previous_button.setFixedSize(120, 42)
        self.previous_button.clicked.connect(lambda: self.move(-1))
        row.addWidget(self.previous_button)
        self.next_button = QPushButton("Save && Next ▶")
        self.next_button.setToolTip("Ctrl+Enter")
        self.next_button.setStyleSheet(BLUE_BUTTON)
        self.next_button.clicked.connect(lambda: self.move(1))
        row.addWidget(self.next_button)
        form.addLayout(row)
        splitter.addWidget(right)
        splitter.setSizes([400, 760])

        self.category_box.currentIndexChanged.connect(lambda _i: self.refresh())
        self.show_box.currentIndexChanged.connect(lambda _i: self.refresh())
        self.search.textChanged.connect(lambda _t: self.refresh())
        self.list.currentItemChanged.connect(self.on_item_changed)
        self.list.itemClicked.connect(lambda _item: self.start_typing())
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self, activated=lambda: self.move(1))

    def open(self):
        """Called from the menu: start fresh."""
        self.current = None
        self.message.clear()
        self.category_box.blockSignals(True)
        self.category_box.clear()
        self.category_box.addItem("All categories", None)
        for path, data in read_all():
            self.category_box.addItem(category_name(path, data), path.name)
        self.category_box.blockSignals(False)
        self.refresh()
        self.start_typing()

    def wanted(self, sign: dict) -> bool:
        show = self.show_box.currentText()
        return (show == self.ALL or (show == self.NO_ENGLISH and not text_of(sign, "meaning_english"))
                or (show == self.NO_NEPALI and not text_of(sign, "meaning_nepali")))

    def refresh(self):
        """Read the files again and list the signs that match the filters."""
        if not self.save_current():
            return
        try:
            files = read_all()
        except ValueError as exc:
            QMessageBox.critical(self, "Can't read the dictionary", str(exc))
            return
        only = self.category_box.currentData()
        query = normalize_word(self.search.text())
        self.current = None
        self.list.blockSignals(True)
        self.list.clear()
        done = total = 0
        for path, data in files:
            for sign in data["signs"]:
                total += 1
                done += bool(text_of(sign, "meaning_english"))
                if (only and path.name != only) or not self.wanted(sign):
                    continue
                if query and not matches(sign, query):
                    continue
                item = QListWidgetItem()
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setData(Qt.UserRole, (path, category_name(path, data), sign))
                self.show_item(item)
                self.list.addItem(item)
        self.list.blockSignals(False)
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(done)
        self.list.setCurrentRow(0)
        self.show_sign(self.list.currentItem())

    @staticmethod
    def show_item(item: QListWidgetItem):
        sign = item.data(Qt.UserRole)[2]
        done = bool(text_of(sign, "meaning_english"))
        item.setText(("✔ " if done else "") + sign_name(sign))
        item.setForeground(QColor("#1a7f37" if done else "#1f2328"))

    def show_sign(self, item: QListWidgetItem | None):
        self.current = item
        for widget in (*self.boxes.values(), self.next_button, self.previous_button, self.edit_button):
            widget.setEnabled(item is not None)
        if item is None:
            self.where.clear()
            self.words.setText("No signs to show here")
            self.others.clear()
            for box in self.boxes.values():
                box.clear()
            return
        _path, category, sign = item.data(Qt.UserRole)
        link = text_of(sign, "same_sign_as")
        self.where.setText(f"{sign.get('sign_id') or 'no tag yet'}   ·   {category}"
                           + (f"   ·   same sign as {link}" if link else ""))
        self.words.setText(sign_name(sign))
        self.others.setText("Other words: " + (", ".join(other_words(sign)) or "none"))
        for key, box in self.boxes.items():
            box.setPlainText(text_of(sign, key))

    def start_typing(self):
        self.boxes["meaning_nepali" if self.show_box.currentText() == self.NO_NEPALI else "meaning_english"].setFocus()

    def save_current(self) -> bool:
        """Saves the shown sign if its text was changed. False only if saving failed."""
        if self.current is None:
            return True
        path, category, sign = self.current.data(Qt.UserRole)
        texts = {key: " ".join(box.toPlainText().split()) for key, box in self.boxes.items()}
        if all(texts[key] == " ".join(text_of(sign, key).split()) for key in texts):
            return True
        had_english = bool(text_of(sign, "meaning_english"))
        try:
            saved = save_meaning(path, sign, texts["meaning_english"], texts["meaning_nepali"])
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Not saved", str(exc))
            return False
        self.current.setData(Qt.UserRole, (path, category, saved))
        self.show_item(self.current)
        self.progress.setValue(self.progress.value() + bool(texts["meaning_english"]) - had_english)
        self.message.setText(f"Saved: {sign_name(saved)}")
        return True

    def edit_words(self):
        if self.current is None or not self.save_current():
            return
        path, category, sign = self.current.data(Qt.UserRole)
        try:
            dialog = EditDialog(self, path, category, sign)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Can't read the dictionary", str(exc))
            return
        if dialog.exec_() == QDialog.Accepted:
            self.current.setData(Qt.UserRole, (path, category, dialog.saved))
            self.show_item(self.current)
            self.show_sign(self.current)
            self.message.setText(f"Saved: {sign_name(dialog.saved)}")

    def on_item_changed(self, item: QListWidgetItem | None, _previous):
        if item is self.current:
            return
        if self.save_current():
            self.show_sign(item)
        else:  # stay on the sign that could not be saved
            QTimer.singleShot(0, lambda: self.list.setCurrentItem(self.current))

    def move(self, step: int):
        """Save, then go to the next sign that still needs a meaning (or one sign back)."""
        if self.current is None or not self.save_current():
            return
        row = self.list.row(self.current) + step
        while step > 0 and row < self.list.count() and not self.wanted(self.list.item(row).data(Qt.UserRole)[2]):
            row += 1
        if 0 <= row < self.list.count():
            self.list.setCurrentRow(row)
            self.start_typing()
        elif step > 0:
            self.message.setText("This was the last sign of this list.")

    def closing(self) -> bool:
        return self.save_current() or QMessageBox.question(
            self, "Exit?", "The last meaning was not saved. Exit anyway?") == QMessageBox.Yes


class MovePage(QWidget):
    NEW = "＋ New category…"

    def __init__(self, go_back):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 16)
        head = QHBoxLayout()
        back = QPushButton("◀ Menu")
        back.setFixedSize(100, 34)
        back.clicked.connect(go_back)
        head.addWidget(back)
        head.addWidget(label("Move signs", 16, bold=True), 1)
        layout.addLayout(head)

        row = QHBoxLayout()
        self.from_box, self.to_box = QComboBox(), QComboBox()
        for title, box in (("From", self.from_box), ("To", self.to_box)):
            row.addWidget(label(title, 13, bold=True))
            box.setFont(QFont("Nirmala UI", 13))
            box.setMinimumHeight(38)
            box.setMaxVisibleItems(20)
            row.addWidget(box, 1)
            row.addSpacing(12)
        layout.addLayout(row)

        self.name = QLineEdit(placeholderText="Name of the new category, e.g. Finance")
        self.name.setFont(QFont("Nirmala UI", 22))
        self.name.setMinimumHeight(60)
        layout.addWidget(self.name)
        self.name_nepali = QLineEdit(placeholderText="Nepali name (can stay empty)")
        self.name_nepali.setFont(QFont("Nirmala UI", 14))
        self.name_nepali.setMinimumHeight(38)
        layout.addWidget(self.name_nepali)

        row = QHBoxLayout()
        self.search = QLineEdit(placeholderText="Search the signs…  (ticked signs stay ticked)")
        self.search.setMinimumHeight(32)
        self.search.textChanged.connect(self.filter)
        row.addWidget(self.search, 1)
        self.count = label("", 12, bold=True)
        self.count.setMinimumWidth(170)
        self.count.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.count)
        layout.addLayout(row)

        self.list = sign_list()
        self.list.itemChanged.connect(lambda _item: self.update_buttons())
        layout.addWidget(self.list, 1)

        row = QHBoxLayout()
        self.message = label("", 12, color="#1a7f37")
        row.addWidget(self.message, 1)
        self.move_button = QPushButton()
        self.move_button.setStyleSheet(BLUE_BUTTON)
        self.move_button.clicked.connect(self.move_ticked)
        row.addWidget(self.move_button)
        layout.addLayout(row)
        self.from_box.currentIndexChanged.connect(lambda _i: self.list_signs())
        self.to_box.currentIndexChanged.connect(lambda _i: self.update_buttons())
        self.name.textChanged.connect(lambda _t: self.update_buttons())

    def open(self):
        self.message.clear()
        self.reload(merger.FINAL_DIR / MISC_FILE, None)

    def reload(self, source: Path, target: Path | None):
        """Read the categories again and choose these two."""
        categories = [(category_name(path, data), path) for path, data in read_all()]
        for box, chosen, first in ((self.from_box, source, []), (self.to_box, target, [(self.NEW, None)])):
            box.blockSignals(True)
            box.clear()
            for name, path in first + categories:
                box.addItem(name, path)
                if path == chosen:
                    box.setCurrentIndex(box.count() - 1)
            box.blockSignals(False)
        self.name.clear()
        self.name_nepali.clear()
        self.list_signs()

    def list_signs(self):
        self.message.clear()
        self.list.blockSignals(True)
        self.list.clear()
        try:
            signs = load_dictionary(self.from_box.currentData())["signs"]
        except (OSError, ValueError) as exc:
            signs = []
            QMessageBox.critical(self, "Can't read the category", str(exc))
        for sign in signs:
            item = QListWidgetItem(sign_name(sign))
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            item.setData(Qt.UserRole, sign)
            item.setToolTip(text_of(sign, "meaning_english"))
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.search.clear()
        self.update_buttons()

    def items(self) -> list[QListWidgetItem]:
        return [self.list.item(k) for k in range(self.list.count())]

    def ticked(self) -> list[dict]:
        return [item.data(Qt.UserRole) for item in self.items() if item.checkState() == Qt.Checked]

    def filter(self):
        query = normalize_word(self.search.text())
        for item in self.items():
            item.setHidden(bool(query) and not matches(item.data(Qt.UserRole), query))

    def update_buttons(self):
        n = len(self.ticked())
        new = self.to_box.currentData() is None
        self.name.setVisible(new)
        self.name_nepali.setVisible(new)
        self.count.setText(f"{n} of {self.list.count()} ticked")
        self.move_button.setText("Create category" if new else "Move signs")
        place = filename_for(self.name.text()) != ".json" if new else self.to_box.currentData() != self.from_box.currentData()
        self.move_button.setEnabled(n > 0 and place)

    def move_ticked(self):
        signs, source, target = self.ticked(), self.from_box.currentData(), self.to_box.currentData()
        category = " ".join(self.name.text().split())
        nepali = " ".join(self.name_nepali.text().split())
        names = "\n".join(sign_name(s) for s in signs[:15]) + (f"\n… and {len(signs) - 15} more" if len(signs) > 15 else "")
        try:
            question = f"Move {len(signs)} sign(s) to “{self.to_box.currentText()}”?"
            if target is None:
                target = find_category(category)
                if target is None:
                    question = f"Create “{category}” ({filename_for(category)}) and move {len(signs)} sign(s) into it?"
                else:
                    question = f"“{category}” already exists ({target.name}).\n\nMove {len(signs)} sign(s) to it?"
            if QMessageBox.question(self, "Move signs", f"{question}\n\n{names}") != QMessageBox.Yes:
                return
            target = move_signs(source, {sign_key(s) for s in signs}, target, category, nepali)
            self.reload(source, target)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Nothing was moved", str(exc))
            return
        self.message.setText(f"Moved {len(signs)} sign(s) to {target.name}.")

    def closing(self) -> bool:
        return True


class AddPage(QWidget):
    def __init__(self, go_back):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 16)
        head = QHBoxLayout()
        back = QPushButton("◀ Menu")
        back.setFixedSize(100, 34)
        back.clicked.connect(lambda: self.closing() and go_back())
        head.addWidget(back)
        head.addWidget(label("Add a sign", 16, bold=True), 1)
        layout.addLayout(head)
        layout.addSpacing(8)

        self.form = WordForm()
        self.category_box = QComboBox()
        self.category_box.setFont(QFont("Nirmala UI", 13))
        self.category_box.setMinimumHeight(36)
        self.category_box.setMaxVisibleItems(20)
        self.form.insertRow(0, label("Category", 11, bold=True), self.category_box)
        for key, title in (("meaning_english", "English meaning"), ("meaning_nepali", "Nepali meaning")):
            box = QLineEdit(placeholderText="can stay empty")
            box.setFont(QFont("Nirmala UI", 13))
            box.setMinimumHeight(34)
            self.form.addRow(label(title, 11), box)
            setattr(self, key, box)
        layout.addLayout(self.form)
        self.similar = label("", 12, color="#9a6700")
        layout.addWidget(self.similar)
        layout.addStretch(1)
        row = QHBoxLayout()
        self.message = label("", 12, color="#1a7f37")
        row.addWidget(self.message, 1)
        self.add_button = QPushButton("Add sign")
        self.add_button.setStyleSheet(BLUE_BUTTON)
        self.add_button.clicked.connect(self.add)
        row.addWidget(self.add_button)
        layout.addLayout(row)
        for key in ("primary_english", "primary_nepali"):
            self.form.boxes[key].textChanged.connect(lambda _t: self.show_similar())

    def open(self):
        self.message.clear()
        self.reload(merger.FINAL_DIR / UNCATEGORIZED_FILE)

    def reload(self, chosen: Path):
        """Read the categories again and empty the boxes."""
        files = read_all()
        self.signs = [(category_name(path, data), sign) for path, data in files for sign in data["signs"]]
        self.category_box.clear()
        self.category_box.addItem(UNCATEGORIZED, merger.FINAL_DIR / UNCATEGORIZED_FILE)
        for path, data in files:
            if path.name != UNCATEGORIZED_FILE:
                self.category_box.addItem(category_name(path, data), path)
                if path == chosen:
                    self.category_box.setCurrentIndex(self.category_box.count() - 1)
        self.form.fill({})
        self.meaning_english.clear()
        self.meaning_nepali.clear()
        self.show_similar()
        self.form.boxes["primary_english"].setFocus()

    def show_similar(self):
        """Signs that already have one of these words, so that nothing is added twice."""
        typed = {normalize_word(self.form.boxes[key].text()) for key in ("primary_english", "primary_nepali")} - {""}
        found = [f"{sign_name(sign)}  ({category})" for category, sign in self.signs
                 if typed & {normalize_word(w) for w in (*word_pair(sign), *other_words(sign))}]
        self.similar.setText("Already in the dictionary:\n" + "\n".join(found[:6]) if found else "")

    def add(self):
        path = self.category_box.currentData()
        try:
            sign = {**self.form.words(), "meaning_english": " ".join(self.meaning_english.text().split()),
                    "meaning_nepali": " ".join(self.meaning_nepali.text().split())}
            sign = add_sign(path, sign)
            self.reload(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Not added", str(exc))
            return
        self.message.setText(f"Added {sign_name(sign)} to {path.name}. Option 1 gives it a tag.")

    def closing(self) -> bool:
        boxes = (*self.form.boxes.values(), self.meaning_english, self.meaning_nepali)
        return not any(box.text().strip() for box in boxes) or QMessageBox.question(
            self, "Not added yet", "The sign was not added yet. Leave without adding it?") == QMessageBox.Yes


class ModifierWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NSL Dictionary Modifier")
        available = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1200, int(available.width() * 0.95)), min(820, int(available.height() * 0.92)))
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.menu_page = self.build_menu()
        self.meaning_page = MeaningPage(self.show_menu)
        self.move_page = MovePage(self.show_menu)
        self.add_page = AddPage(self.show_menu)
        for page in (self.menu_page, self.meaning_page, self.move_page, self.add_page):
            self.stack.addWidget(page)
        self.show_menu()

    def build_menu(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addStretch(1)
        layout.addWidget(label("NSL DICTIONARY MODIFIER", 15, bold=True, center=True))
        self.summary = label("", 11, color="#555555", center=True)
        layout.addWidget(self.summary)
        self.menu_message = label("", 11, color="#1a7f37", center=True)
        layout.addWidget(self.menu_message)
        layout.addSpacing(16)
        for text, note, action in (
            ("1.  Assign sign tags", "Gives every sign without a tag its own, like NSL-0001.", self.tags),
            ("2.  Write meanings", "Goes through the signs that have no meaning yet. You can also correct their words.",
             lambda: self.open_page(self.meaning_page)),
            ("3.  Move signs", "From one category to another, or to a new one.",
             lambda: self.open_page(self.move_page)),
            ("4.  Add a sign", "For signs that are not in the dictionary yet.",
             lambda: self.open_page(self.add_page)),
        ):
            button = QPushButton(text)
            button.setStyleSheet(MENU_BUTTON)
            button.setFixedWidth(540)
            button.clicked.connect(lambda _checked=False, a=action: a())
            layout.addWidget(button, 0, Qt.AlignHCenter)
            layout.addWidget(label(note, 10, color="#555555", center=True))
            layout.addSpacing(14)
        layout.addStretch(2)
        return page

    def show_menu(self, message: str = ""):
        self.menu_message.setText(message or "")
        try:
            files = read_all()
            signs = [sign for _path, data in files for sign in data["signs"]]
            missing, _next, problems = check_tags(files)
            no_meaning = sum(not text_of(sign, "meaning_english") for sign in signs)
            text = (f"{len(signs)} signs in {len(files)} categories   ·   {missing} without a tag   ·   "
                    f"{no_meaning} without an English meaning")
            self.summary.setText(text + (f"   ·   {len(problems)} tag problem(s)" if problems else ""))
        except ValueError as exc:
            self.summary.setText(str(exc))
        self.stack.setCurrentWidget(self.menu_page)

    def open_page(self, page):
        try:
            page.open()
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Can't read the dictionary", str(exc))
            return
        self.stack.setCurrentWidget(page)

    def tags(self):
        try:
            missing, number, problems = check_tags(read_all())
            if problems:
                more = f"\n… and {len(problems) - 10} more" if len(problems) > 10 else ""
                QMessageBox.warning(self, "Check these tags",
                                    "These tags need to be corrected by hand. They will not be changed:\n\n"
                                    + "\n".join(problems[:10]) + more)
            if not missing:
                QMessageBox.information(self, "Sign tags", "Every sign already has a tag.")
                return
            last = number + missing - 1
            tags = make_tag(number) if missing == 1 else f"{make_tag(number)} to {make_tag(last)}"
            if QMessageBox.question(self, "Assign sign tags",
                                    f"{missing} sign(s) have no tag. They will get {tags}.\n\n"
                                    "Tags that are already there stay the same. Continue?") != QMessageBox.Yes:
                return
            given = assign_tags()
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Can't assign tags", str(exc))
            self.show_menu()
            return
        self.show_menu(f"Added {given} tag(s).")

    def closeEvent(self, event):
        page = self.stack.currentWidget()
        if page is not self.menu_page and not page.closing():
            event.ignore()
            return
        event.accept()


def main():
    app = QApplication(sys.argv)
    if not (merger.FINAL_DIR / MISC_FILE).exists():
        QMessageBox.critical(None, "Dictionary not found",
                             f"{MISC_FILE} is not in {merger.FINAL_DIR}.\nPut the final_dictionary folder there first.")
        return
    window = ModifierWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
