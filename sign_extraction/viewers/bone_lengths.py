"""
Shows the length of each bone of a sign JSON, frame by frame, as bars.
Steady bars mean steady bone lengths.

    python bone_lengths.py [sign.json]      (default: test_sign.json in this folder)

Q / Esc = quit
"""
import json
import sys
import math
from pathlib import Path

import cv2
import numpy as np

# ========== Configuration ==========
VIEWERS_DIR  = Path(__file__).resolve().parent
DEFAULT_JSON = VIEWERS_DIR / "test_sign.json"
WINDOW_WIDTH = 1350
WINDOW_HEIGHT = 920
FPS = 15              # Used when the JSON has no meta.capture_fps

BAR_MAX_HEIGHT = 110  # Max bar height in pixels; each row's longest bone fills it


def choose_json():
    """JSON path from the command line, or test_sign.json next to this file."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    if not path.exists():
        raise SystemExit(f"JSON not found: {path}")
    return path


# ========== Bone Definitions grouped by Category ==========
GROUPS = {
    "TORSO & CORE": [
        ("Torso L", 11, 23, "pose"),
        ("Torso R", 12, 24, "pose"),
        ("Shoulders", 11, 12, "pose"),
        ("Hips", 23, 24, "pose"),
    ],
    "ARMS & LEGS": [
        ("L Upper Leg", 23, 25, "pose"),
        ("R Upper Leg", 24, 26, "pose"),
        ("L Lower Leg", 25, 27, "pose"),
        ("R Lower Leg", 26, 28, "pose"),
        ("L Upper Arm", 11, 13, "pose"),
        ("R Upper Arm", 12, 14, "pose"),
        ("L Lower Arm", 13, 15, "pose"),
        ("R Lower Arm", 14, 16, "pose"),
        ("L Foot", 29, 31, "pose"),
        ("R Foot", 30, 32, "pose"),
    ],
    "LEFT HAND": [
        ("LH Wrist-Mid", 0, 9, "left_hand"),
        ("LH Mid 1", 9, 10, "left_hand"),
        ("LH Mid 2", 10, 11, "left_hand"),
        ("LH Mid Tip", 11, 12, "left_hand"),
        ("LH Index 1", 5, 6, "left_hand"),
        ("LH Index 2", 6, 7, "left_hand"),
        ("LH Index Tip", 7, 8, "left_hand"),
        ("LH Thumb 1", 1, 2, "left_hand"),
        ("LH Thumb 2", 2, 3, "left_hand"),
        ("LH Thumb Tip", 3, 4, "left_hand"),
    ],
    "RIGHT HAND": [
        ("RH Wrist-Mid", 0, 9, "right_hand"),
        ("RH Mid 1", 9, 10, "right_hand"),
        ("RH Mid 2", 10, 11, "right_hand"),
        ("RH Mid Tip", 11, 12, "right_hand"),
        ("RH Index 1", 5, 6, "right_hand"),
        ("RH Index 2", 6, 7, "right_hand"),
        ("RH Index Tip", 7, 8, "right_hand"),
        ("RH Thumb 1", 1, 2, "right_hand"),
        ("RH Thumb 2", 2, 3, "right_hand"),
        ("RH Thumb Tip", 3, 4, "right_hand"),
    ]
}

ALL_BONES = []
for group_name, bone_list in GROUPS.items():
    ALL_BONES.extend(bone_list)

# ========== Helper Functions ==========
def bone_length(landmarks, i, j):
    if i >= len(landmarks) or j >= len(landmarks):
        return 0.0
    li, lj = landmarks[i], landmarks[j]
    if li.get("visibility", 1.0) < 0.3 or lj.get("visibility", 1.0) < 0.3:
        return 0.0
    dx = li["x"] - lj["x"]
    dy = li["y"] - lj["y"]
    dz = li["z"] - lj["z"]
    return math.sqrt(dx*dx + dy*dy + dz*dz)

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


def load_data(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    add_missing_legs(data)
    frames = data.get("frames", [])
    meta = data.get("meta", {})
    fps = meta.get("capture_fps") or FPS
    units = meta.get("units", "unknown")
    if not frames:
        print("Error: No frames found in JSON.")
        sys.exit(1)

    all_lengths = []
    for frame in frames:
        lm = frame.get("landmarks", {})
        pose = lm.get("pose", [])
        left_hand = lm.get("left_hand", [])
        right_hand = lm.get("right_hand", [])
        
        lengths = []
        for name, i, j, side in ALL_BONES:
            if side == "pose":
                l = bone_length(pose, i, j)
            elif side == "left_hand":
                l = bone_length(left_hand, i, j)
            else:
                l = bone_length(right_hand, i, j)
            lengths.append(l)
        all_lengths.append(lengths)

    max_lengths = np.max(np.array(all_lengths), axis=0)
    bone_to_idx = {bone[0]: idx for idx, bone in enumerate(ALL_BONES)}

    # Sort within each group from biggest to smallest
    sorted_groups = {}
    group_scales = {}
    for group_name, bone_list in GROUPS.items():
        sorted_list = sorted(bone_list, key=lambda b: max_lengths[bone_to_idx[b[0]]], reverse=True)
        sorted_groups[group_name] = sorted_list
        longest = max(max_lengths[bone_to_idx[b[0]]] for b in bone_list)
        group_scales[group_name] = BAR_MAX_HEIGHT / longest if longest > 1e-9 else 0.0

    return frames, all_lengths, bone_to_idx, sorted_groups, group_scales, fps, units

# ========== Animation Loop ==========
def animate(frames, all_lengths, bone_to_idx, sorted_groups, group_scales, fps, units, title):
    frame_idx = 0
    total_frames = len(frames)

    card_w = 42
    bar_w = 14

    bg_color = (255, 255, 255)
    bar_bg_color = (235, 235, 235)
    bar_color = (210, 100, 30)
    text_color = (30, 30, 30)
    group_header_color = (140, 60, 0)
    border_color = (200, 200, 200)

    # Vertical offset starting points for the separate rows
    row_starts_y = [190, 400, 610, 820]

    while True:
        canvas = np.ones((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8) * 255

        # Header: frame, time and scale note
        info = f"Frame: {frame_idx+1}/{total_frames}  |  Time: {frames[frame_idx]['timestamp_sec']:.3f}s"
        cv2.putText(canvas, info, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1, cv2.LINE_AA)
        
        scale_legend = f"Units: {units}. In each row, the longest bone of the whole sign fills the bar."
        cv2.putText(canvas, scale_legend, (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, group_header_color, 1, cv2.LINE_AA)

        current_lengths = all_lengths[frame_idx]

        # Draw each group in its own row
        for row_idx, (group_name, bone_list) in enumerate(sorted_groups.items()):
            y_base = row_starts_y[row_idx]
            current_x = 180  # Leave room on the left for the row title

            # Section Title on the Left Side
            cv2.putText(canvas, group_name, (20, y_base - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, group_header_color, 2, cv2.LINE_AA)

            for bone_name, i, j, side in bone_list:
                b_idx = bone_to_idx[bone_name]
                val_m = current_lengths[b_idx]

                bar_h_px = int(val_m * group_scales[group_name])
                bar_h_px_clamped = min(bar_h_px, BAR_MAX_HEIGHT)

                x = current_x

                # Background bar container
                cv2.rectangle(canvas, (x + 10, y_base - BAR_MAX_HEIGHT), (x + 10 + bar_w, y_base), bar_bg_color, -1)

                # Filled vertical bar growing upward
                if bar_h_px_clamped > 0:
                    cv2.rectangle(canvas, (x + 10, y_base - bar_h_px_clamped), (x + 10 + bar_w, y_base), bar_color, -1)

                # Outline
                cv2.rectangle(canvas, (x + 10, y_base - BAR_MAX_HEIGHT), (x + 10 + bar_w, y_base), border_color, 1)

                # Value label (above bar)
                val_text = f"{val_m:.3f}"
                cv2.putText(canvas, val_text, (x, y_base - bar_h_px_clamped - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1, cv2.LINE_AA)

                # Bone Label (Shortened and printed beneath the bar)
                short_label = bone_name.replace("LH ", "").replace("RH ", "")
                cv2.putText(canvas, short_label[:7], (x - 2, y_base + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, text_color, 1, cv2.LINE_AA)

                current_x += card_w + 18

        cv2.imshow(title, canvas)

        key = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF
        if key == ord('q') or key == 27:
            break
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break

        frame_idx = (frame_idx + 1) % total_frames

    cv2.destroyAllWindows()

# ========== Entry Point ==========
if __name__ == "__main__":
    json_file = choose_json()
    animate(*load_data(json_file), title=f"Bone Lengths - {Path(json_file).name}")