"""
Plays the video with the sign JSON's skeleton drawn on it, plus a side view of the depth.

    python skeleton_on_video.py [sign.json] [video]

Default: test_sign.json and test_sign.mp4 in this folder. For another JSON, its video is
found from the JSON's "source" section (a file with that name in the JSON's folder).

Space = pause | , / . = step one frame | S = side view | C = colour by depth
G = grid | Q / Esc = quit
"""
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# ============================================================
# CONFIG
# ============================================================
TARGET_PREVIEW_WIDTH = 960
SIDE_PANEL_RATIO     = 0.42
SIDE_PANEL_Z_RANGE   = 0.40

VIEWERS_DIR  = Path(__file__).resolve().parent
DEFAULT_JSON = VIEWERS_DIR / "test_sign.json"
DEFAULT_VIDEO = VIEWERS_DIR / "test_sign.mp4"


# ============================================================
# INPUT
# ============================================================
def choose_json():
    """JSON path from the command line, or test_sign.json next to this file."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    if not path.exists():
        raise SystemExit(f"JSON not found: {path}")
    return path


def find_video(json_path, data):
    """Video from the command line, from the JSON's source section, or test_sign.mp4
    next to this file."""
    if len(sys.argv) > 2:
        path = Path(sys.argv[2])
    else:
        path = DEFAULT_VIDEO
        source = data.get("source")
        if isinstance(source, dict) and source.get("video"):
            candidate = json_path.parent / source["video"]
            if candidate.exists():
                path = candidate
    if not path.exists():
        raise SystemExit(f"Video not found: {path}")
    return path


def add_missing_legs(data):
    """Rebuild knees, ankles, heels and toes (body points 25-32) when the JSON leaves them out.
    Each leg hangs straight down from its own hip (23 left, 24 right), using meta.legs."""
    legs = data.get("meta", {}).get("legs")
    for frame in data["frames"]:
        pose = frame["landmarks"]["pose"]
        if len(pose) != 25:
            continue
        if legs is None:
            # No meta.legs: same proportions as the extractor (thigh = shin = 0.85 x torso).
            torso = (pose[11]["y"] + pose[12]["y"]) / 2 - (pose[23]["y"] + pose[24]["y"]) / 2
            legs = {"thigh": 0.85 * torso, "shin": 0.85 * torso, "foot": [0.0, -0.02, 0.15 * torso]}
        built = {}
        for hip, knee, ankle, heel, toe in ((23, 25, 27, 29, 31), (24, 26, 28, 30, 32)):
            h = pose[hip]
            built[knee] = (h["x"], h["y"] - legs["thigh"], h["z"])
            built[ankle] = (h["x"], built[knee][1] - legs["shin"], h["z"])
            built[heel] = built[ankle]
            fx, fy, fz = legs["foot"]
            built[toe] = (built[ankle][0] + fx, built[ankle][1] + fy, built[ankle][2] + fz)
        for i in range(25, 33):
            x, y, z = built[i]
            pose.append({"x": x, "y": y, "z": z, "visibility": 1.0})
    return data


def frame_mapping(data, video_aspect):
    """Constants of: scene_x = nx * scale - offset_x, scene_y = -(ny * h_over_w * scale) + offset_y,
    where nx, ny are 0..1 positions in the video frame."""
    if "constant_scale" in data:
        return data["constant_scale"], data["offset_x"], data["offset_y"], data["h_over_w"]
    aspect = data.get("meta", {}).get("aspect") or video_aspect
    return aspect, aspect / 2.0, 0.5, 1.0 / aspect


JSON_PATH = choose_json()
with open(JSON_PATH, "r", encoding="utf-8") as f:
    js = json.load(f)
add_missing_legs(js)
json_frames = js["frames"]
INPUT_VIDEO = find_video(JSON_PATH, js)

# ============================================================
# OPEN & PROBE
# ============================================================
cap = cv2.VideoCapture(str(INPUT_VIDEO))
if not cap.isOpened():
    raise SystemExit(f"Cannot open {INPUT_VIDEO}")
ret, probe = cap.read()
if not ret:
    raise SystemExit("No frames.")
PROBE_H, PROBE_W = probe.shape[:2]
ASPECT = PROBE_W / PROBE_H
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

video_fps        = cap.get(cv2.CAP_PROP_FPS) or 30.0
total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

display_w = TARGET_PREVIEW_WIDTH
display_h = int(round(display_w / ASPECT))
side_w    = int(round(display_h * SIDE_PANEL_RATIO))

json_times = np.array([fr["timestamp_sec"] for fr in json_frames], dtype=np.float64)
json_fps   = 1.0 / np.median(np.diff(json_times)) if len(json_times) > 1 else video_fps

print(f"Video: {INPUT_VIDEO} {PROBE_W}x{PROBE_H} @ {video_fps:.2f} fps")
print(f"JSON : {JSON_PATH} {len(json_frames)} frames @ ~{json_fps:.2f} fps")

def get_json_index(t_sec):
    return int(np.argmin(np.abs(json_times - t_sec)))

# ============================================================
# SCENE -> VIDEO PIXEL
# ============================================================
SCALE, OFFSET_X, OFFSET_Y, H_OVER_W = frame_mapping(js, ASPECT)

def out_to_pixel(lm):
    xn = (lm["x"] + OFFSET_X) / SCALE
    yn = (OFFSET_Y - lm["y"]) / (SCALE * H_OVER_W)
    return int(round(xn * display_w)), int(round(yn * display_h))

_z_lo, _z_hi = -0.3, 0.3
for fr in json_frames:
    zs = [p["z"] for p in fr["landmarks"]["pose"] if p["visibility"] > 0.5]
    if zs:
        _z_lo, _z_hi = min(zs) - 0.02, max(zs) + 0.02
        break

def z_to_bgr(z):
    t = float(np.clip((z - _z_lo) / max(_z_hi - _z_lo, 1e-6), 0, 1))
    return (int(255*(1-t)), int(80*(1-abs(t-0.5)*2)), int(255*t))

# ============================================================
# DRAW
# ============================================================
POSE_CONN = list(mp.solutions.holistic.POSE_CONNECTIONS)
HAND_CONN = list(mp.solutions.holistic.HAND_CONNECTIONS)

def draw_skel(img, lms, conns, solid, faint, color_by_z=False, radius=3):
    if not lms:
        return
    n = len(lms)
    for i, j in conns:
        if i >= n or j >= n: continue
        a, b = lms[i], lms[j]
        if a["visibility"] < 0.05 or b["visibility"] < 0.05:
            continue
        col = z_to_bgr((a["z"]+b["z"])*0.5) if color_by_z else (
            faint if (a["visibility"] < 0.9 or b["visibility"] < 0.9) else solid)
        cv2.line(img, out_to_pixel(a), out_to_pixel(b), col, 2, cv2.LINE_AA)
    for lm in lms:
        if lm["visibility"] < 0.05: continue
        col = z_to_bgr(lm["z"]) if color_by_z else (
            faint if lm["visibility"] < 0.9 else solid)
        cv2.circle(img, out_to_pixel(lm), radius, col, -1, cv2.LINE_AA)

def draw_grid(img, w, h):
    cx, cy = w // 2, h // 2
    for x in range(0, w, max(1, w // 8)):
        cv2.line(img, (x, 0), (x, h), (50, 50, 50), 1)
    for y in range(0, h, max(1, h // 8)):
        cv2.line(img, (0, y), (w, y), (50, 50, 50), 1)
    cv2.line(img, (cx, 0), (cx, h), (0, 255, 255), 1)
    cv2.line(img, (0, cy), (w, cy), (0, 255, 255), 1)
    cv2.circle(img, (cx, cy), 6, (0, 255, 255), 2)

def draw_side(landmarks, w, h):
    canvas = np.full((h, w, 3), 30, dtype=np.uint8)
    cv2.line(canvas, (w // 2, 0), (w // 2, h), (70, 70, 70), 1)
    def zy(z, y):
        return (int(np.clip(w*0.5 + (z/SIDE_PANEL_Z_RANGE)*(w*0.45), 0, w-1)),
                int(np.clip(h*0.5 - y*h*0.9, 0, h-1)))
    def draw_set(lms, conns, color, faint):
        if not lms: return
        n = len(lms)
        for i, j in conns:
            if i >= n or j >= n: continue
            a, b = lms[i], lms[j]
            if a["visibility"] < 0.05 or b["visibility"] < 0.05: continue
            col = faint if (a["visibility"] < 0.9 or b["visibility"] < 0.9) else color
            cv2.line(canvas, zy(a["z"], a["y"]), zy(b["z"], b["y"]), col, 2, cv2.LINE_AA)
        for lm in lms:
            if lm["visibility"] < 0.05: continue
            col = faint if lm["visibility"] < 0.9 else color
            cv2.circle(canvas, zy(lm["z"], lm["y"]), 3, col, -1, cv2.LINE_AA)
    draw_set(landmarks.get("pose"),       POSE_CONN, (0, 200, 255), (0, 120, 160))
    draw_set(landmarks.get("left_hand"),  HAND_CONN, (0, 220, 0),   (0, 130, 0))
    draw_set(landmarks.get("right_hand"), HAND_CONN, (255, 160, 0), (160, 100, 0))
    cv2.putText(canvas, "SIDE VIEW (z -> right)", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return canvas

# ============================================================
# PLAYBACK
# ============================================================
paused, show_side, color_by_z, show_grid = False, True, False, True
vid_idx, current_idx = 0, 0
delay_ms = max(1, int(1000 / video_fps))
cache = {"idx": -1, "frame": None, "landmarks": None, "j": 0}

WINDOW_TITLE = f"Skeleton on Video - {JSON_PATH.name}"
cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_TITLE,
                 display_w + (side_w if show_side else 0), display_h)

while vid_idx < total_vid_frames:
    if paused and cache["idx"] == vid_idx and cache["frame"] is not None:
        frame = cache["frame"].copy(); landmarks = cache["landmarks"]; j_idx = cache["j"]
    else:
        if current_idx > vid_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, vid_idx); current_idx = vid_idx
        while current_idx < vid_idx:
            cap.read(); current_idx += 1
        ret, raw = cap.read()
        if not ret: break
        current_idx += 1
        frame = cv2.resize(raw, (display_w, display_h), interpolation=cv2.INTER_AREA)
        t_sec = vid_idx / video_fps
        j_idx = get_json_index(t_sec)
        landmarks = json_frames[j_idx]["landmarks"]
        cache.update(idx=vid_idx, frame=frame.copy(), landmarks=landmarks, j=j_idx)

    if show_grid: draw_grid(frame, display_w, display_h)
    draw_skel(frame, landmarks["pose"],       POSE_CONN, (0, 0, 255),     (0, 0, 140),    color_by_z, 3)
    draw_skel(frame, landmarks["left_hand"],  HAND_CONN, (0, 220, 0),     (0, 130, 0),    color_by_z, 2)
    draw_skel(frame, landmarks["right_hand"], HAND_CONN, (255, 160, 0),   (160, 100, 0),  color_by_z, 2)

    t_sec = vid_idx / video_fps
    hud = (f"vid {vid_idx:4d}/{total_vid_frames}  t={t_sec:6.2f}s  "
           f"json#{j_idx:4d}  [space=s=side c=z g=grid , . = step]")
    cv2.rectangle(frame, (0, 0), (display_w, 26), (0, 0, 0), -1)
    cv2.putText(frame, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (220, 220, 220), 1, cv2.LINE_AA)

    composite = np.hstack([frame, draw_side(landmarks, side_w, display_h)]) if show_side else frame
    cv2.imshow(WINDOW_TITLE, composite)
    key = cv2.waitKey(delay_ms if not paused else 30) & 0xFF

    if key in (ord('q'), 27): break
    elif key == ord(' '): paused = not paused
    elif key == ord('s'):
        show_side = not show_side
        cv2.resizeWindow(WINDOW_TITLE,
                         display_w + (side_w if show_side else 0), display_h)
    elif key == ord('c'): color_by_z = not color_by_z
    elif key == ord('g'): show_grid = not show_grid
    elif key in (ord(','), 81):
        vid_idx = max(0, vid_idx - 1); paused = True
    elif key in (ord('.'), 83):
        vid_idx = min(total_vid_frames - 1, vid_idx + 1); paused = True
    else:
        if not paused: vid_idx += 1

cap.release()
cv2.destroyAllWindows()