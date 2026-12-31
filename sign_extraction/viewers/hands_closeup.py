"""
Shows both hands of a sign JSON close up in 3D, with the length of every finger bone.

    python hands_closeup.py [sign.json]      (default: test_sign.json in this folder)

Mouse drag / arrow keys = rotate | wheel = tilt | Space = pause | , / . = step one frame
R = reset view | Q / Esc = quit
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# ============================================================
# CONFIG
# ============================================================
VIEWERS_DIR  = Path(__file__).resolve().parent
DEFAULT_JSON = VIEWERS_DIR / "test_sign.json"
WINDOW_WIDTH = 1700
WINDOW_HEIGHT = 930
VIEW_WIDTH = 800                 # Left side: two vertically stacked 3D hands
FPS = 5                          # Slow playback, to follow the fingers

MOUSE_ROTATION_SENSITIVITY = 0.5
KEY_ROTATION_STEP = 5.0
WHEEL_ROTATION_SENSITIVITY = 0.5

# ============================================================
# HAND CONNECTIONS
# The first 20 are finger bones; the last 3 are palm cross-connections.
# ============================================================
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (0, 9), (9, 10), (10, 11), (11, 12),     # middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (5, 9), (9, 13), (13, 17),               # palm
]

CONNECTION_LABELS = [
    "Th 0-1", "Th 1-2", "Th 2-3", "Th 3-4",
    "Ix 0-5", "Ix 5-6", "Ix 6-7", "Ix 7-8",
    "Md 0-9", "Md 9-10", "Md 10-11", "Md 11-12",
    "Rg 0-13", "Rg 13-14", "Rg 14-15", "Rg 15-16",
    "Pk 0-17", "Pk 17-18", "Pk 18-19", "Pk 19-20",
    "Palm 5-9", "Palm 9-13", "Palm 13-17",
]

# OpenCV uses BGR colours.
FINGER_COLORS = {
    "thumb":  (190, 100, 190),
    "index":  (220, 150, 40),
    "middle": (70, 170, 70),
    "ring":   (40, 145, 220),
    "pinky":  (50, 80, 220),
    "palm":   (125, 125, 125),
}

CONNECTION_GROUPS = [
    "thumb", "thumb", "thumb", "thumb",
    "index", "index", "index", "index",
    "middle", "middle", "middle", "middle",
    "ring", "ring", "ring", "ring",
    "pinky", "pinky", "pinky", "pinky",
    "palm", "palm", "palm",
]

# ============================================================
# JSON INPUT
# ============================================================
def choose_json():
    """JSON path from the command line, or test_sign.json next to this file."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    if not path.exists():
        raise SystemExit(f"JSON not found: {path}")
    return path


def load_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    frames = data.get("frames")
    if not isinstance(frames, list):
        raise ValueError("JSON must contain a top-level 'frames' list.")
    return frames


def get_hand_points(frame_data, hand_name):
    """Return raw XYZ points for one hand, or None if it is not present."""
    try:
        landmarks = frame_data["landmarks"][hand_name]
    except (KeyError, TypeError):
        return None

    if not isinstance(landmarks, list) or len(landmarks) < 21:
        return None

    points = np.array(
        [[float(lm["x"]), float(lm["y"]), float(lm["z"])] for lm in landmarks[:21]],
        dtype=np.float64,
    )
    visibility = np.array(
        [float(lm.get("visibility", 1.0)) for lm in landmarks[:21]],
        dtype=np.float64,
    )

    # The generated JSON represents an absent hand as 21 zero points
    # with visibility 0. Treat that as missing rather than a hand at origin.
    if not np.any(visibility > 0.0):
        return None
    if not np.any(np.abs(points) > 1e-12):
        return None
    return points


def connection_lengths(points):
    if points is None:
        return None
    return [float(np.linalg.norm(points[b] - points[a])) for a, b in HAND_CONNECTIONS]


def find_global_max_length(frames):
    """Use one fixed chart scale for both hands and every frame."""
    maximum = 0.0
    for frame in frames:
        for hand_name in ("left_hand", "right_hand"):
            pts = get_hand_points(frame, hand_name)
            lengths = connection_lengths(pts)
            if lengths:
                maximum = max(maximum, max(lengths))
    return maximum if maximum > 1e-12 else 1.0


def find_global_hand_radius(frames):
    """Largest wrist-relative radius, so both hands fit at a stable scale."""
    maximum = 0.0
    for frame in frames:
        for hand_name in ("left_hand", "right_hand"):
            pts = get_hand_points(frame, hand_name)
            if pts is not None:
                rel = pts - pts[0]
                maximum = max(maximum, float(np.max(np.linalg.norm(rel, axis=1))))
    return maximum if maximum > 1e-12 else 0.1

# ============================================================
# VIEW BASIS AND 3D PROJECTION
# ============================================================
def get_plane_basis(azimuth_deg, elevation_deg):
    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)

    n = np.array([
        np.cos(el) * np.sin(az),
        np.sin(el),
        np.cos(el) * np.cos(az),
    ], dtype=np.float64)
    n /= np.linalg.norm(n)

    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n, up))) > 0.99:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    u = np.cross(up, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    return u, v, n


def project_relative_point(point, wrist, u, v, origin, scale):
    """Project a wrist-relative point; each hand gets its own screen origin."""
    offset = np.asarray(point, dtype=np.float64) - np.asarray(wrist, dtype=np.float64)
    x = origin[0] + float(np.dot(offset, u)) * scale
    y = origin[1] - float(np.dot(offset, v)) * scale
    return int(round(x)), int(round(y))

# ============================================================
# DRAWING: 3D HANDS
# ============================================================
def draw_hand(canvas, points, u, v, origin, scale, title, panel_bounds):
    x0, y0, x1, y1 = panel_bounds
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (238, 238, 238), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (x0 + 16, y0 + 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (35, 35, 35), 2, cv2.LINE_AA)

    if points is None:
        cv2.putText(canvas, "NOT DETECTED", (x0 + 25, y0 + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (110, 110, 110), 2, cv2.LINE_AA)
        return

    screen_points = [
        project_relative_point(p, points[0], u, v, origin, scale)
        for p in points
    ]

    # Hand drawing: connections and landmark dots only; no landmark numbers
    # or wrist/origin annotations are drawn over the figure.
    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, screen_points[a], screen_points[b],
                 (35, 35, 35), 2, cv2.LINE_AA)

    for idx, pt in enumerate(screen_points):
        radius = 4 if idx == 0 else 3
        cv2.circle(canvas, pt, radius, (125, 125, 125), -1, cv2.LINE_AA)


def draw_arrow(canvas, start, end, color, thickness=2, tip_len=13, tip_width=5):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = float(np.hypot(dx, dy))
    if length < 1.0:
        return
    dx, dy = dx / length, dy / length
    px, py = -dy, dx
    base_x, base_y = end[0] - dx * tip_len, end[1] - dy * tip_len
    p1 = (int(base_x + px * tip_width), int(base_y + py * tip_width))
    p2 = (int(base_x - px * tip_width), int(base_y - py * tip_width))
    cv2.line(canvas, start, end, color, thickness, cv2.LINE_AA)
    cv2.fillPoly(canvas, [np.array([end, p1, p2], dtype=np.int32)], color)


def draw_axis_gizmo(canvas, u, v, n):
    center = (VIEW_WIDTH - 48, 42)
    axis_len = 23
    cv2.circle(canvas, center, 31, (248, 248, 248), -1)
    cv2.circle(canvas, center, 31, (175, 175, 175), 1, cv2.LINE_AA)

    axes = [
        (np.array([1.0, 0.0, 0.0]), "X", (0, 0, 220)),
        (np.array([0.0, 1.0, 0.0]), "Y", (0, 145, 230)),
        (np.array([0.0, 0.0, 1.0]), "Z", (220, 60, 20)),
    ]
    for axis, label, color in axes:
        px = center[0] + int(np.dot(axis, u) * axis_len)
        py = center[1] - int(np.dot(axis, v) * axis_len)
        end = (px, py)
        draw_arrow(canvas, center, end, color, thickness=2, tip_len=9, tip_width=4)
        cv2.putText(canvas, label, (px + 3, py - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)

# ============================================================
# DRAWING: LIVE LENGTH BARS
# ============================================================
def draw_length_panel(canvas, x0, width, title, points, global_max, frame_idx):
    top = 72
    bottom = WINDOW_HEIGHT - 26
    x1 = x0 + width
    cv2.rectangle(canvas, (x0, top), (x1, bottom), (238, 238, 238), -1)
    cv2.rectangle(canvas, (x0, top), (x1, bottom), (185, 185, 185), 1)

    cv2.putText(canvas, title, (x0 + 12, top + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(canvas, "3D distance | current JSON frame", (x0 + 12, top + 49),
                cv2.FONT_HERSHEY_PLAIN, 0.9, (90, 90, 90), 1, cv2.LINE_AA)

    lengths = connection_lengths(points)
    if lengths is None:
        cv2.putText(canvas, "HAND NOT DETECTED", (x0 + 24, top + 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (110, 110, 110), 2, cv2.LINE_AA)
        lengths = [None] * len(HAND_CONNECTIONS)

    label_x = x0 + 12
    bar_x = x0 + 91
    value_x = x1 - 76
    bar_width = max(35, value_x - bar_x - 10)
    row_top = top + 78
    row_height = 32
    bar_height = 13

    # Shared reference scale across both hands and all frames.
    for tick_frac in (0.25, 0.50, 0.75, 1.0):
        tx = bar_x + int(bar_width * tick_frac)
        cv2.line(canvas, (tx, row_top - 5), (tx, row_top + row_height * len(HAND_CONNECTIONS) - 5),
                 (218, 218, 218), 1)

    for i, (label, value) in enumerate(zip(CONNECTION_LABELS, lengths)):
        y = row_top + i * row_height
        cv2.putText(canvas, label, (label_x, y + 15),
                    cv2.FONT_HERSHEY_PLAIN, 0.88, (55, 55, 55) if value is not None else (155, 155, 155),
                    1, cv2.LINE_AA)

        # Bar background and current raw 3D length.
        cv2.rectangle(canvas, (bar_x, y + 4), (bar_x + bar_width, y + 4 + bar_height),
                      (222, 222, 222), -1)
        if value is not None:
            fraction = float(np.clip(value / global_max, 0.0, 1.0))
            fill_w = int(round(bar_width * fraction))
            color = FINGER_COLORS[CONNECTION_GROUPS[i]]
            if fill_w > 0:
                cv2.rectangle(canvas, (bar_x, y + 4), (bar_x + fill_w, y + 4 + bar_height),
                              color, -1)
            value_text = f"{value:.4f}"
        else:
            value_text = "--"

        cv2.putText(canvas, value_text, (value_x, y + 15),
                    cv2.FONT_HERSHEY_PLAIN, 0.88, (45, 45, 45) if value is not None else (150, 150, 150),
                    1, cv2.LINE_AA)

    # Scale endpoints make the chart units explicit without assuming meters.
    scale_y = bottom - 14
    cv2.putText(canvas, "0", (bar_x, scale_y),
                cv2.FONT_HERSHEY_PLAIN, 0.8, (105, 105, 105), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{global_max:.4f} (max)", (bar_x + bar_width - 112, scale_y),
                cv2.FONT_HERSHEY_PLAIN, 0.8, (105, 105, 105), 1, cv2.LINE_AA)

# ============================================================
# MAIN APPLICATION
# ============================================================
def main():
    json_path = choose_json()
    try:
        frames = load_json(json_path)
    except Exception as exc:
        raise SystemExit(f"Could not load JSON: {exc}")

    if not frames:
        raise SystemExit("The JSON contains no animation frames.")

    total_frames = len(frames)
    global_max_length = find_global_max_length(frames) * 1.05
    global_hand_radius = find_global_hand_radius(frames)

    # Each hand gets the full viewport width in its own horizontal row.
    # A single scale is shared by both hands and all frames.
    hand_row_height = (WINDOW_HEIGHT - 92) / 2.0
    hand_scale = min(
        ((VIEW_WIDTH - 70) * 0.5) / global_hand_radius,
        ((hand_row_height - 68) * 0.5) / global_hand_radius,
    ) * 0.92

    chart_x = VIEW_WIDTH
    chart_width = WINDOW_WIDTH - VIEW_WIDTH
    chart_gap = 10
    panel_width = (chart_width - 3 * chart_gap) // 2
    left_panel_x = chart_x + chart_gap
    right_panel_x = left_panel_x + panel_width + chart_gap

    window_title = f"Hands Close-up - {Path(json_path).name}"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, WINDOW_WIDTH, WINDOW_HEIGHT)

    frame_idx = 0
    is_paused = False
    azimuth = 0.0
    elevation = 0.0
    is_dragging = False
    prev_mouse_x = 0
    prev_mouse_y = 0

    def on_mouse(event, x, y, flags, param):
        nonlocal azimuth, elevation, is_dragging, prev_mouse_x, prev_mouse_y

        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            is_dragging = True
            prev_mouse_x, prev_mouse_y = x, y
        elif event == cv2.EVENT_MOUSEMOVE and is_dragging:
            dx, dy = x - prev_mouse_x, y - prev_mouse_y
            azimuth += dx * MOUSE_ROTATION_SENSITIVITY
            elevation = min(89.0, max(-89.0, elevation - dy * MOUSE_ROTATION_SENSITIVITY))
            prev_mouse_x, prev_mouse_y = x, y
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            is_dragging = False
        elif event == cv2.EVENT_MOUSEWHEEL:
            elevation = min(89.0, max(-89.0, elevation + flags * WHEEL_ROTATION_SENSITIVITY))
        elif hasattr(cv2, "EVENT_MOUSEHWHEEL") and event == cv2.EVENT_MOUSEHWHEEL:
            azimuth += flags * WHEEL_ROTATION_SENSITIVITY

    cv2.setMouseCallback(window_title, on_mouse)
    delay_ms = max(1, int(1000 / max(FPS, 1)))

    print("Hands Close-up")
    print(f"JSON: {json_path}")
    print(f"Frames: {total_frames}")
    print("Hands are stacked vertically. Controls: drag=rotate | wheel=tilt | horizontal wheel=turn | arrows=rotate")
    print("         Space=pause/play | ,/.=step frame | R=reset view | Q/Esc=quit")

    while True:
        if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
            break

        canvas = np.full((WINDOW_HEIGHT, WINDOW_WIDTH, 3), 250, dtype=np.uint8)
        frame = frames[frame_idx]
        u, v, n = get_plane_basis(azimuth, elevation)

        # Left region: full-width hand views stacked vertically.
        cv2.rectangle(canvas, (0, 0), (VIEW_WIDTH - 1, WINDOW_HEIGHT - 1), (248, 248, 248), -1)
        middle_y = WINDOW_HEIGHT // 2
        cv2.line(canvas, (8, middle_y), (VIEW_WIDTH - 8, middle_y),
                 (215, 215, 215), 1)

        left_points = get_hand_points(frame, "left_hand")
        right_points = get_hand_points(frame, "right_hand")

        top_bounds = (8, 72, VIEW_WIDTH - 8, middle_y - 5)
        bottom_bounds = (8, middle_y + 5, VIEW_WIDTH - 8, WINDOW_HEIGHT - 12)
        left_origin = (VIEW_WIDTH // 2, (top_bounds[1] + top_bounds[3]) // 2 + 12)
        right_origin = (VIEW_WIDTH // 2, (bottom_bounds[1] + bottom_bounds[3]) // 2 + 12)

        draw_hand(canvas, left_points, u, v, left_origin, hand_scale,
                  "LEFT HAND  |  ORIGIN 1", top_bounds)
        draw_hand(canvas, right_points, u, v, right_origin, hand_scale,
                  "RIGHT HAND  |  ORIGIN 2", bottom_bounds)
        draw_axis_gizmo(canvas, u, v, n)

        # Right region: 23 current-frame 3D lengths for each hand.
        draw_length_panel(canvas, left_panel_x, panel_width, "LEFT HAND CONNECTIONS",
                          left_points, global_max_length, frame_idx)
        draw_length_panel(canvas, right_panel_x, panel_width, "RIGHT HAND CONNECTIONS",
                          right_points, global_max_length, frame_idx)

        # Global HUD and playback information.
        timestamp = frame.get("timestamp_sec", None)
        timestamp_text = f" | t={float(timestamp):.3f}s" if timestamp is not None else ""
        state_text = "PAUSED" if is_paused else "PLAYING"
        cv2.putText(canvas, f"Frame {frame_idx + 1}/{total_frames}{timestamp_text}   [{state_text}]",
                    (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Hand geometry is wrist-relative; bars are raw 3D Euclidean lengths (not affected by view rotation).",
                    (14, 52), cv2.FONT_HERSHEY_PLAIN, 0.95, (85, 85, 85), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Az: {azimuth:.1f}  El: {elevation:.1f}",
                    (VIEW_WIDTH - 210, WINDOW_HEIGHT - 20),
                    cv2.FONT_HERSHEY_PLAIN, 0.9, (90, 90, 90), 1, cv2.LINE_AA)

        cv2.imshow(window_title, canvas)
        key = cv2.waitKeyEx(delay_ms)

        if key in (27, ord("q"), ord("Q")):
            break
        elif key & 0xFF == 32:  # Space
            is_paused = not is_paused
        elif key in (ord(","), ord("<")):
            is_paused = True
            frame_idx = (frame_idx - 1) % total_frames
        elif key in (ord("."), ord(">")):
            is_paused = True
            frame_idx = (frame_idx + 1) % total_frames
        elif key in (ord("r"), ord("R")):
            azimuth, elevation = 0.0, 0.0
        elif key in (2424832, 81, 65361):       # Left arrow
            azimuth -= KEY_ROTATION_STEP
        elif key in (2555904, 83, 65363):       # Right arrow
            azimuth += KEY_ROTATION_STEP
        elif key in (2490368, 82, 65362):       # Up arrow
            elevation = min(89.0, elevation + KEY_ROTATION_STEP)
        elif key in (2621440, 84, 65364):       # Down arrow
            elevation = max(-89.0, elevation - KEY_ROTATION_STEP)

        if not is_paused:
            frame_idx = (frame_idx + 1) % total_frames

    cv2.destroyAllWindows()
    print("Application closed cleanly.")


if __name__ == "__main__":
    main()
