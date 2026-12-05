"""
Reads one photographed dictionary page.

  1. Reads all words on the page with their positions (Tesseract, Nepali + English).
  2. Finds the sign boxes (OpenCV). Boxes are only a helper: words in different boxes are
     never paired, and text outside the grid's columns (e.g. the neighbouring page) is ignored.
  3. First page only: finds the category title, searching from top to bottom for the text
     that best matches the folder name. The title and everything above it are not signs.
  4. Pairs each Nepali label with the English label right under it (or beside it).

This file has no GUI, so it can be tested on its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps

# ============================================================
# SETTINGS (tune these if results are poor)
# ============================================================
OCR_LANGUAGE = "nep+eng"
OCR_MAX_SIDE = 3000       # photos are shrunk to this size before reading (faster, still sharp enough)
MIN_CONFIDENCE = 15       # Tesseract word confidence (0-100); lower words are treated as noise
SHORT_WORD_LETTERS = 3    # words this short are usually bits of drawings read as letters...
SHORT_WORD_CONFIDENCE = 85  # ...so they are kept only with at least this confidence (e.g. "Ox", "Pig")
TITLE_GOOD_MATCH = 0.75   # first text (top to bottom) at least this similar to the folder name is the title
TITLE_OK_MATCH = 0.45     # otherwise the best text above this; otherwise the title is left empty
LABEL_AREA = 0.45         # inside a sign box, only words in this bottom fraction are read (the rest is drawing)
NOT_SIGNS = {("वा", "or")}  # "वा / OR" between two ways of signing is not a sign
# Text printed on every page that is never a sign (case is ignored).
IGNORE_TEXT_RE = re.compile(r"asterisk|roman\s*version|^note\b|^words with\b", re.IGNORECASE)

DEVANAGARI_LETTER_RE = re.compile(r"[ऀ-ॣ॰-ॿ]")  # Devanagari without its digits
LATIN_RE = re.compile(r"[A-Za-z]")
EDGE_JUNK = " |_—–-:;,.'\"`~!•*=+<>\\"
TITLE_STOPWORDS = {"and", "of", "the", "unit"}


# ============================================================
# DATA
# ============================================================
@dataclass
class Word:
    text: str
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self):
        return self.left + self.width

    @property
    def bottom(self):
        return self.top + self.height

    @property
    def script(self) -> str | None:
        nepali = len(DEVANAGARI_LETTER_RE.findall(self.text))
        english = len(LATIN_RE.findall(self.text))
        if nepali == english == 0:
            return None
        return "ne" if nepali >= english else "en"


@dataclass
class Chunk:
    """Words that belong together: same script, on one line (or wrapped onto the next), close to each other."""
    words: list[Word]

    @property
    def text(self):
        return " ".join(w.text for w in self.words)

    @property
    def script(self):
        return self.words[0].script

    @property
    def left(self):
        return min(w.left for w in self.words)

    @property
    def right(self):
        return max(w.right for w in self.words)

    @property
    def top(self):
        return min(w.top for w in self.words)

    @property
    def bottom(self):
        return max(w.bottom for w in self.words)

    @property
    def line_height(self):
        return max(w.height for w in self.words)

    @property
    def box(self):
        return [self.left, self.top, self.right - self.left, self.bottom - self.top]

    @property
    def center(self):
        return ((self.left + self.right) / 2, (self.top + self.bottom) / 2)


@dataclass
class PageResult:
    signs: list[dict] = field(default_factory=list)      # {"nepali", "english", "box": [x, y, w, h]}
    problems: list[str] = field(default_factory=list)    # things the user should check
    boxes: list[list[int]] = field(default_factory=list)
    title: str = ""
    title_nepali: str = ""
    title_box: list[int] | None = None


# ============================================================
# IMAGE AND OCR
# ============================================================
def load_gray(path: Path) -> np.ndarray:
    """Load a photo upright (phone rotation applied) as grayscale. Works with non-English paths."""
    with Image.open(path) as source:
        upright = ImageOps.exif_transpose(source)
        return np.array(upright.convert("L"))


def clean_word(raw: str) -> str:
    return str(raw or "").strip().strip(EDGE_JUNK)


def content_area(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box of the photo content, without large pure-white borders (edited photos have them,
    and they make Tesseract return nothing)."""
    rows = np.where((gray < 250).mean(axis=1) > 0.02)[0]
    cols = np.where((gray < 250).mean(axis=0) > 0.02)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, gray.shape[1], gray.shape[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def ocr_words(gray: np.ndarray, psm: int = 11, region=None) -> list[Word]:
    """
    Read words with their positions (in full-size page coordinates).
    psm 11 = sparse text scattered around a page; psm 6 = one block of text (a single label).
    region = (x0, y0, x1, y1) to read only part of the page; default is the whole photo content.
    """
    x0, y0, x1, y1 = region if region is not None else content_area(gray)
    gray = gray[max(0, y0):y1, max(0, x0):x1]
    x0, y0 = max(0, x0), max(0, y0)
    if gray.size == 0:
        return []
    scale = min(1.0, OCR_MAX_SIDE / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    image = ImageOps.autocontrast(Image.fromarray(gray))
    data = pytesseract.image_to_data(
        image,
        lang=OCR_LANGUAGE,
        config=f"--oem 1 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    words = []
    for i, raw in enumerate(data["text"]):
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError):
            confidence = -1
        text = clean_word(raw)
        if confidence < MIN_CONFIDENCE or not text:
            continue
        letters = len(DEVANAGARI_LETTER_RE.findall(text)) + len(LATIN_RE.findall(text))
        if letters <= SHORT_WORD_LETTERS and confidence < SHORT_WORD_CONFIDENCE:
            continue
        word = Word(
            text,
            round(data["left"][i] / scale) + x0,
            round(data["top"][i] / scale) + y0,
            round(data["width"][i] / scale),
            round(data["height"][i] / scale),
        )
        if word.script is not None:
            words.append(word)
    return words


def contains(box, point) -> bool:
    x, y, w, h = box
    return x <= point[0] <= x + w and y <= point[1] <= y + h


def overlaps(a, b) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def sort_reading_order(items: list, box_of=lambda item: item) -> list:
    """Rows top to bottom, each row left to right."""
    rows: list[list] = []
    for item in sorted(items, key=lambda i: box_of(i)[1]):
        first = box_of(rows[-1][0]) if rows else None
        if first is not None and box_of(item)[1] < first[1] + first[3] * 0.5:
            rows[-1].append(item)
        else:
            rows.append([item])
    return [item for row in rows for item in sorted(row, key=lambda i: box_of(i)[0])]


# ============================================================
# SIGN BOXES (helper)
# ============================================================
def find_sign_boxes(gray: np.ndarray) -> list[list[int]]:
    """
    Find sign boxes: white areas enclosed by long straight border lines.
    Drawings and text are removed first by keeping only long horizontal/vertical lines.
    Boxes cut off by the photo edge (e.g. the neighbouring page) are ignored.
    """
    full_h, full_w = gray.shape
    scale = min(1.0, 1500 / max(full_h, full_w))
    small = cv2.resize(gray, (round(full_w * scale), round(full_h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else gray
    h, w = small.shape

    binary = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12)
    # Thicken first, so slightly tilted border lines (photo not perfectly straight) still count as straight.
    thick_h = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    thick_v = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1)))
    horizontal = cv2.morphologyEx(thick_h, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 20), 1)))
    vertical = cv2.morphologyEx(thick_v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 20))))
    # Bridge breaks along each line (faint parts of a border).
    horizontal = cv2.morphologyEx(horizontal, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 15), 1)))
    vertical = cv2.morphologyEx(vertical, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 15))))
    lines = cv2.bitwise_or(horizontal, vertical)
    k = max(5, int(0.015 * max(h, w)))  # close the small gaps left at rounded corners
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))

    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(lines), connectivity=4)
    boxes = []
    for i in range(1, count):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue  # touches the photo edge
        if bw < 0.07 * w or bh < 0.05 * h or bw > 0.7 * w or bh > 0.5 * h:
            continue  # too small or too big to be one sign
        if area < 0.7 * bw * bh:
            continue  # not box shaped
        boxes.append([round(x / scale), round(y / scale), round(bw / scale), round(bh / scale)])
    return sort_reading_order(tidy_boxes(boxes))


def tidy_boxes(boxes: list[list[int]]) -> list[list[int]]:
    """Join a box that a straight line in the drawing split in two; drop boxes much shorter than the rest."""
    if len(boxes) < 2:
        return boxes
    median_h = float(np.median([b[3] for b in boxes]))
    merged = True
    while merged:
        merged = False
        for a in boxes:
            for b in boxes:
                if a is b or b[1] < a[1]:
                    continue
                same_column = abs(a[0] - b[0]) < 0.1 * a[2] and abs(a[2] - b[2]) < 0.1 * a[2]
                touching = b[1] - (a[1] + a[3]) < 0.08 * median_h
                combined_h = b[1] + b[3] - a[1]
                if same_column and touching and min(a[3], b[3]) < 0.7 * median_h and combined_h < 1.3 * median_h:
                    a[:] = [min(a[0], b[0]), a[1], max(a[0] + a[2], b[0] + b[2]) - min(a[0], b[0]), combined_h]
                    boxes.remove(b)
                    merged = True
                    break
            if merged:
                break
    median_h = float(np.median([b[3] for b in boxes]))
    return [b for b in boxes if b[3] >= 0.6 * median_h]


# ============================================================
# WORDS -> CHUNKS
# ============================================================
def box_index(boxes: list[list[int]], point) -> int | None:
    return next((i for i, b in enumerate(boxes) if contains(b, point)), None)


def make_chunks(words: list[Word], boxes: list[list[int]]) -> list[Chunk]:
    # 1. Rows: words whose vertical middles line up.
    rows: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.top + w.bottom) / 2):
        middle = (word.top + word.bottom) / 2
        if rows and min(w.top for w in rows[-1]) <= middle <= max(w.bottom for w in rows[-1]):
            rows[-1].append(word)
        else:
            rows.append([word])

    # 2. Split each row where the script changes or there is a big gap.
    chunks: list[Chunk] = []
    for row in rows:
        row.sort(key=lambda w: w.left)
        current = [row[0]]
        for word in row[1:]:
            previous = current[-1]
            gap = word.left - previous.right
            if word.script != previous.script or gap > 1.5 * max(word.height, previous.height):
                chunks.append(Chunk(current))
                current = [word]
            else:
                current.append(word)
        chunks.append(Chunk(current))

    # 3. Drop text printed on every page (footer note).
    chunks = [c for c in chunks if not IGNORE_TEXT_RE.search(c.text)]

    # 4. Join a chunk with the same-script chunk right under it (a label wrapped onto two lines),
    #    only inside the same box.
    merged = True
    while merged:
        merged = False
        for a in chunks:
            for b in chunks:
                if a is b or a.script != b.script or box_index(boxes, a.center) != box_index(boxes, b.center):
                    continue
                horizontal = min(a.right, b.right) - max(a.left, b.left)
                if 0 <= b.top - a.bottom < 0.8 * a.line_height and horizontal > 0.3 * min(a.right - a.left, b.right - b.left):
                    a.words.extend(b.words)
                    chunks.remove(b)
                    merged = True
                    break
            if merged:
                break
    return chunks


# ============================================================
# TITLE (first page only)
# ============================================================
def title_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]+", text.casefold()) if len(t) > 1 and t not in TITLE_STOPWORDS]


def title_score(text: str, folder_name: str) -> float:
    folder = title_tokens(folder_name.replace("_", " "))
    line = title_tokens(text)
    if not folder or not line:
        return 0.0
    return sum(max(SequenceMatcher(None, f, t).ratio() for t in line) for f in folder) / len(folder)


def clean_title(text: str) -> str:
    text = re.sub(r"\s*/\s*", "/", text.strip())
    return text.strip("()[]{} ").strip()


def find_title(chunks: list[Chunk], boxes: list[list[int]], folder_name: str):
    """
    Search all text from top to bottom: the first text that clearly matches the folder name is the title.
    If none matches clearly, only the text above the first row of boxes is considered.
    Returns (title, nepali_title, title_box, chunks_to_remove).
    """
    everything = sorted(chunks, key=lambda c: c.top)
    if not everything:
        return "", "", None, []
    title = next((c for c in everything if title_score(c.text, folder_name) >= TITLE_GOOD_MATCH), None)
    if title is None:
        limit = min((b[1] for b in boxes), default=None) if len(boxes) >= 2 else None
        above = [c for c in everything if limit is None or c.center[1] < limit] or everything
        best = max(above, key=lambda c: title_score(c.text, folder_name))
        if title_score(best.text, folder_name) < TITLE_OK_MATCH:
            return "", "", None, []  # nothing matches the folder name: leave the title empty
        title = best

    # The Nepali text closest to an English title (above, below or beside it) is its Nepali name.
    partner = None
    if title.script == "en":
        best_gap = 2.5 * title.line_height
        for other in everything:
            if other.script != "ne":
                continue
            horizontal_overlap = min(other.right, title.right) - max(other.left, title.left)
            vertical_overlap = min(other.bottom, title.bottom) - max(other.top, title.top)
            if horizontal_overlap > 0:
                gap = max(other.top - title.bottom, title.top - other.bottom)
            elif vertical_overlap > 0.5 * title.line_height:
                gap = max(other.left - title.right, title.left - other.right) / 2
            else:
                continue
            if gap < best_gap:
                partner, best_gap = other, gap

    # The title, its Nepali name and everything above them are not signs.
    lowest = max(title.bottom, partner.bottom if partner else 0)
    remove = [c for c in chunks if c is title or c is partner or c.center[1] < lowest]
    return clean_title(title.text), clean_title(partner.text) if partner else "", title.box, remove


# ============================================================
# PAIR NEPALI WITH ENGLISH
# ============================================================
def pair_chunks(chunks: list[Chunk], boxes: list[list[int]]):
    nepali = [c for c in chunks if c.script == "ne"]
    english = [c for c in chunks if c.script == "en"]
    candidates = []
    for n in nepali:
        n_box = box_index(boxes, n.center)
        for e in english:
            if box_index(boxes, e.center) != n_box:
                continue  # never pair across boxes
            size = max(n.line_height, e.line_height)
            horizontal = min(n.right, e.right) - max(n.left, e.left)
            vertical_overlap = min(n.bottom, e.bottom) - max(n.top, e.top)
            if horizontal > 0:  # stacked
                gap = e.top - n.bottom if e.top >= n.top else n.top - e.bottom + size  # Nepali above is normal
                if gap < 3 * size:
                    shift = abs((n.left + n.right) - (e.left + e.right)) / 2
                    candidates.append((max(gap, 0) + shift, n, e))
            elif vertical_overlap > 0.5 * size:  # side by side
                gap = max(e.left - n.right, n.left - e.right)
                if gap < 12 * size:
                    candidates.append((1.5 * gap, n, e))

    used, signs = set(), []
    for _, n, e in sorted(candidates, key=lambda c: c[0]):
        if id(n) in used or id(e) in used:
            continue
        used.update({id(n), id(e)})
        if (normalize(n.text), normalize(e.text)) in NOT_SIGNS:
            continue
        box_i = box_index(boxes, n.center)
        if box_i is not None:
            box = boxes[box_i]
        else:
            left, top = min(n.left, e.left), min(n.top, e.top)
            box = [left, top, max(n.right, e.right) - left, max(n.bottom, e.bottom) - top]
        # Position of the label, used only to put the signs in reading order.
        label = [min(n.left, e.left), min(n.top, e.top), 1, 4 * size_of(n, e)]
        signs.append({"nepali": n.text, "english": e.text, "box": box, "_label": label})

    signs = sort_reading_order(signs, box_of=lambda s: s["_label"])
    for s in signs:
        del s["_label"]
    leftovers = [c for c in chunks if id(c) not in used]
    return signs, leftovers


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def size_of(*chunks: Chunk) -> int:
    return max(c.line_height for c in chunks)


# ============================================================
# WHOLE PAGE
# ============================================================
def read_page(path: Path, folder_name: str | None = None) -> PageResult:
    """Read one page. Pass folder_name only for the first page of a folder, to also find the title."""
    gray = load_gray(path)
    page_w = gray.shape[1]
    result = PageResult(boxes=find_sign_boxes(gray))
    words = ocr_words(gray)

    # Ignore text outside the columns of the grid (neighbouring page at the photo edge).
    if len(result.boxes) >= 2:
        left = min(b[0] for b in result.boxes) - 0.04 * page_w
        right = max(b[0] + b[2] for b in result.boxes) + 0.04 * page_w
        words = [w for w in words if left <= (w.left + w.right) / 2 <= right]

    # Inside a box, the drawing is at the top and the label at the bottom: skip words in the drawing.
    def in_drawing(word: Word) -> bool:
        middle = ((word.left + word.right) / 2, (word.top + word.bottom) / 2)
        i = box_index(result.boxes, middle)
        return i is not None and middle[1] < result.boxes[i][1] + result.boxes[i][3] * (1 - LABEL_AREA)

    if folder_name is not None:
        # Title first, on all the text (the title can sit inside something that looks like a box).
        all_chunks = make_chunks(words, [])
        result.title, result.title_nepali, result.title_box, remove = find_title(all_chunks, result.boxes, folder_name)
        removed_words = {id(w) for c in remove for w in c.words}
        words = [w for w in words if id(w) not in removed_words]
        if result.title_box:
            title_middle = (result.title_box[0] + result.title_box[2] / 2, result.title_box[1] + result.title_box[3] / 2)
            result.boxes = [b for b in result.boxes if not contains(b, title_middle)]

    words = [w for w in words if not in_drawing(w)]
    chunks = make_chunks(words, result.boxes)
    result.signs, leftovers = pair_chunks(chunks, result.boxes)

    # Second try for boxes that gave no sign: read only that box's label area, as one block of text.
    filled = set()
    for i, box in enumerate(result.boxes):
        if any(s["box"] is box for s in result.signs):
            continue
        x, y, w, h = box
        region = (x + int(w * 0.04), y + int(h * (1 - LABEL_AREA)), x + w - int(w * 0.04), y + h - int(h * 0.03))
        label_words = [lw for lw in ocr_words(gray, psm=6, region=region) if not IGNORE_TEXT_RE.search(lw.text)]
        label_words.sort(key=lambda lw: (lw.top // max(1, lw.height), lw.left))
        nepali = " ".join(lw.text for lw in label_words if lw.script == "ne")
        english = " ".join(lw.text for lw in label_words if lw.script == "en")
        # If one language still could not be read, keep the sign with that part empty for the user to fill.
        in_box = [c for c in leftovers if box_index(result.boxes, c.center) == i]
        nepali = nepali or " ".join(c.text for c in in_box if c.script == "ne")
        english = english or " ".join(c.text for c in in_box if c.script == "en")
        if (nepali or english) and (normalize(nepali), normalize(english)) not in NOT_SIGNS:
            result.signs.append({"nepali": nepali, "english": english, "box": box})
            filled.add(i)
            if not nepali or not english:
                missing = "Nepali" if not nepali else "English"
                result.problems.append(f"[{path.name}] \"{nepali or english}\": {missing} could not be read, fill it in")
    if filled:
        result.signs = sort_reading_order(result.signs, box_of=lambda s: s["box"])
        leftovers = [c for c in leftovers if box_index(result.boxes, c.center) not in filled]

    for chunk in leftovers:
        if len(DEVANAGARI_LETTER_RE.findall(chunk.text)) + len(LATIN_RE.findall(chunk.text)) >= 3:
            result.problems.append(f"[{path.name}] not paired: {chunk.text}")
    for number, box in enumerate(result.boxes, start=1):
        if not any(s["box"] is box for s in result.signs):
            result.problems.append(f"[{path.name}] box {number} at {box[:2]}: no sign read from it")
    return result
