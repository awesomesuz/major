"""
Records a sign from the webcam and extracts its landmarks.

Each take is saved in extracted_data/from_live_camera/ as two files:
    livecam_YYYYMMDD_HHMMSS.mp4    the recorded video
    <sign name>.json               the landmarks; its "source" section names the video

Review screen: type the sign name, then click a button.
Enter = save & next | Esc = exit without saving
"""
import re
import sys
import time
from itertools import count
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SIGN_EXTRACTION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIGN_EXTRACTION_DIR / "video_to_json"))
from main import extract, save_json

# ============================================================
# CONFIG
# ============================================================
CAMERA_INDEX   = 0
DURATION       = 3           # Seconds recorded per take
COUNTDOWN      = 3
VIDEO_FPS      = 30          # Frame rate of the saved video
FPS_TARGET     = 15          # Frame rate of the JSON
PREVIEW_HEIGHT = 360

WINDOW_NAME = "Live Camera Sign Recorder"
OUTPUT_DIR  = SIGN_EXTRACTION_DIR / "extracted_data" / "from_live_camera"


# ============================================================
# WINDOW HELPERS
# ============================================================
def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def show_status(frame, pw, ph, text):
    """Show one frame with a line of text, e.g. while the take is being extracted."""
    shown = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
    cv2.resizeWindow(WINDOW_NAME, pw, ph)
    cv2.putText(shown, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 140, 255), 2)
    cv2.imshow(WINDOW_NAME, shown)
    cv2.waitKey(1)


# ============================================================
# COUNTDOWN AND RECORDING
# ============================================================
def show_countdown(cap, pw, ph, message=""):
    start = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= COUNTDOWN:
            return True

        ret, frame = cap.read()
        if not ret:
            cv2.waitKey(1)
            continue

        remaining = COUNTDOWN - int(elapsed)
        small = cv2.resize(frame, (pw, ph))
        cv2.putText(small, f"Starting in {remaining}...", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        if message:
            cv2.putText(small, message[:70], (20, ph - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW_NAME, small)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or window_closed():
            return False


def record_take(cap, pw, ph, message=""):
    """Countdown, then record DURATION seconds of camera frames.
    Returns (frames, times, start time), or None if cancelled."""
    if not show_countdown(cap, pw, ph, message):
        return None

    frames = []
    times = []
    failed_reads = 0
    started_at = datetime.now()
    start = time.perf_counter()

    while True:
        ret, frame = cap.read()
        elapsed = time.perf_counter() - start

        if elapsed >= DURATION:
            break

        if not ret:
            failed_reads += 1
            if failed_reads >= 30:
                print("Camera repeatedly failed to provide frames.")
                break
            continue

        failed_reads = 0
        frames.append(frame)
        times.append(elapsed)

        preview = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.putText(preview, f"REC  {max(0.0, DURATION - elapsed):.1f}s", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow(WINDOW_NAME, preview)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or window_closed():
            return None

    if not frames:
        return None
    return frames, times, started_at


def to_constant_fps(frames, times):
    """Camera frames arrive at uneven times. For each VIDEO_FPS time point, take the
    closest recorded frame (ties go to the earlier one), so the saved video plays at
    real speed."""
    relative = np.asarray(times, dtype=np.float64) - times[0]
    count = max(1, int(round(DURATION * VIDEO_FPS)))
    out = []

    for k in range(count):
        target = k / float(VIDEO_FPS)
        i = int(np.searchsorted(relative, target))
        if i <= 0:
            chosen = 0
        elif i >= len(relative):
            chosen = len(relative) - 1
        elif abs(relative[i - 1] - target) <= abs(relative[i] - target):
            chosen = i - 1
        else:
            chosen = i
        out.append(frames[chosen])

    return out


# ============================================================
# REVIEW AND SIGN NAME
# ============================================================
PANEL_HEIGHT = 150
REVIEW_BUTTONS = [
    ("retake",    "RETAKE",      (180, 100, 20)),
    ("save_next", "SAVE & NEXT", (155, 95, 25)),
    ("save_exit", "SAVE & EXIT", (45, 135, 55)),
]


def review(frames, pw, ph, initial_name="", message=""):
    """Loop the take at real speed above a sign-name field and three buttons.
    Returns (action, typed name); action is retake, save_next, save_exit or quit."""
    input_rect = (16, ph + 34, pw - 16, ph + 70)
    margin, gap = 12, 8
    y1, y2 = ph + 100, ph + PANEL_HEIGHT - 12
    width = (pw - 2 * margin - 2 * gap) // 3
    rects = []
    for i in range(3):
        x1 = margin + i * (width + gap)
        x2 = pw - margin if i == 2 else x1 + width
        rects.append((x1, y1, x2, y2))

    state = {"action": None, "name": str(initial_name or "")[:120]}

    def mouse_callback(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONUP:
            return
        for (action, _label, _color), (x1, ry1, x2, ry2) in zip(REVIEW_BUTTONS, rects):
            if x1 <= x <= x2 and ry1 <= y <= ry2:
                state["action"] = action

    cv2.resizeWindow(WINDOW_NAME, pw, ph + PANEL_HEIGHT)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)
    delay = max(1, int(round(1000 / VIDEO_FPS)))
    index = 0

    while True:
        canvas = np.full((ph + PANEL_HEIGHT, pw, 3), 35, dtype=np.uint8)
        canvas[:ph] = cv2.resize(frames[index], (pw, ph), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, "REVIEW", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
        cv2.putText(canvas, "REVIEW", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(canvas, "SIGN NAME", (16, ph + 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, input_rect[:2], input_rect[2:], (225, 225, 225), 1, cv2.LINE_AA)

        shown = state["name"]
        max_chars = max(8, int((pw - 45) / 11))
        if len(shown) > max_chars:
            shown = "..." + shown[-(max_chars - 3):]
        if shown:
            color = (255, 255, 255)
        else:
            shown, color = "Type sign name here...", (150, 150, 150)
        cv2.putText(canvas, shown, (input_rect[0] + 10, input_rect[1] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

        hint = message or "Enter = save & next  |  Esc = exit without saving"
        cv2.putText(canvas, hint[:90], (16, ph + 89), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (80, 205, 255) if message else (190, 190, 190), 1, cv2.LINE_AA)

        scale = 0.5 if pw >= 560 else 0.38
        for (_action, label, color), (x1, ry1, x2, ry2) in zip(REVIEW_BUTTONS, rects):
            cv2.rectangle(canvas, (x1, ry1), (x2, ry2), color, -1)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.putText(canvas, label, (x1 + max(4, (x2 - x1 - tw) // 2), ry1 + (ry2 - ry1 + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKeyEx(delay)

        if state["action"] is not None:
            return state["action"], state["name"]
        if key != -1:
            code = key & 0xFF
            if code == 27:
                return "quit", state["name"]
            if code == 13:
                return "save_next", state["name"]
            if code in (8, 127):
                state["name"] = state["name"][:-1]
            elif 32 <= code <= 126 and len(state["name"]) < 120:
                state["name"] += chr(code)
        if window_closed():
            return "quit", state["name"]

        index = (index + 1) % len(frames)


def clean_sign_name(raw_name):
    """Spaces become _, characters not allowed in file names are removed.
    Returns "" if nothing usable is left."""
    name = re.sub(r"\s+", "_", str(raw_name or "").strip())
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = re.sub(r"_+", "_", name).strip(" ._")

    reserved = {"CON", "PRN", "AUX", "NUL",
                *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if name.split(".")[0].upper() in reserved or not any(ch.isalnum() for ch in name):
        return ""
    return name


def unique_json_path(sign_name):
    """name.json, or name1.json, name2.json, ... if the name is already used."""
    used = {p.stem.casefold() for p in OUTPUT_DIR.glob("*.json")}
    for number in count(0):
        candidate = sign_name if number == 0 else f"{sign_name}{number}"
        if candidate.casefold() not in used:
            return OUTPUT_DIR / f"{candidate}.json"


# ============================================================
# SAVING
# ============================================================
def write_video(frames, path):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (w, h))
    if not writer.isOpened():
        raise OSError(f"Cannot write video: {path}")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def save_take(frames, started_at, sign_name):
    """Save the video, extract it with video_to_json, and save the JSON under the sign name.
    Returns the JSON path. If anything fails, the video is removed and the error is raised."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    video_path = OUTPUT_DIR / ("livecam_" + started_at.strftime("%Y%m%d_%H%M%S") + ".mp4")
    json_path = unique_json_path(sign_name)

    try:
        write_video(frames, video_path)
        data = extract(video_path, fps_target=FPS_TARGET,
                       source={"type": "live_camera", "video": video_path.name})
        save_json(data, json_path)
    except Exception:
        video_path.unlink(missing_ok=True)
        raise

    print(f"Saved {json_path.name} and {video_path.name} ({len(data['frames'])} frames)")
    return json_path


# ============================================================
# MAIN PROGRAM
# ============================================================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit("Error: Cannot open camera feed.")

    cam_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640
    cam_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480
    pw = max(1, int(round(PREVIEW_HEIGHT * cam_w / cam_h)))
    ph = PREVIEW_HEIGHT

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    print(f"Recording {DURATION}s takes. Saving to: {OUTPUT_DIR}")
    message = ""
    finished = False

    try:
        while not finished:
            cv2.resizeWindow(WINDOW_NAME, pw, ph)
            take = record_take(cap, pw, ph, message)
            if take is None:
                print("Recording cancelled.")
                break

            raw_frames, raw_times, started_at = take
            frames = to_constant_fps(raw_frames, raw_times)
            del take, raw_frames, raw_times

            typed, message = "", ""
            while True:
                action, typed = review(frames, pw, ph, typed, message)
                if action == "quit":
                    print("Exited without saving this take.")
                    finished = True
                    break
                if action == "retake":
                    message = ""
                    break

                sign_name = clean_sign_name(typed)
                if not sign_name:
                    message = "Type a sign name first (letters or numbers)."
                    continue

                show_status(frames[-1], pw, ph, "EXTRACTING...")
                try:
                    json_path = save_take(frames, started_at, sign_name)
                except Exception as exc:
                    print(f"This take was not saved: {exc}")
                    message = f"Not saved: {exc}. Record again."
                    break

                message = f"Saved {json_path.name}"
                finished = action == "save_exit"
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
