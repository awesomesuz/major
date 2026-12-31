"""
Plays a sign JSON as a skeleton that can be rotated in 3D.

    python skeleton_3Dview.py [sign.json]      (default: test_sign.json in this folder)

Mouse drag / arrow keys = rotate | wheel = tilt | Space = pause | Q / Esc = quit
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

VIEWERS_DIR  = Path(__file__).resolve().parent
DEFAULT_JSON = VIEWERS_DIR / "test_sign.json"


def choose_json():
    """JSON path from the command line, or test_sign.json next to this file."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    if not path.exists():
        raise SystemExit(f"JSON not found: {path}")
    return path


# Window Geometry
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 850
CENTER_X = WINDOW_WIDTH // 2
CENTER_Y = WINDOW_HEIGHT // 2

# Scale & Frame Rate (FPS is used when the JSON has no meta.capture_fps)
SCALE_FACTOR = 550
FPS = 15

# Half-length of the drawn X/Y/Z axis lines (scene units)
AXIS_LENGTH = 0.7

# SKELETAL CONNECTIONS MAP
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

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


def load_json(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    fps = data.get('meta', {}).get('capture_fps') or FPS
    add_missing_legs(data)
    return data['frames'], fps

def get_points(frame_data, body_part):
    landmarks = frame_data['landmarks'][body_part]
    return [(lm['x'], lm['y'], lm['z']) for lm in landmarks]

# ============================================================
# ORTHONORMAL BASIS & ARBITRARY PLANE PROJECTION
# ============================================================
def get_plane_basis(azimuth_deg, elevation_deg):
    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)

    nx = np.cos(el) * np.sin(az)
    ny = np.sin(el)
    nz = np.cos(el) * np.cos(az)
    n = np.array([nx, ny, nz], dtype=np.float64)
    n /= np.linalg.norm(n)

    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if np.abs(np.dot(n, up)) > 0.99:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    u = np.cross(up, n)
    u /= np.linalg.norm(u)

    v = np.cross(n, u)
    v /= np.linalg.norm(v)

    return u, v, n

def project_point_to_plane(pt, u, v, n, center_x=CENTER_X, center_y=CENTER_Y, scale=SCALE_FACTOR):
    P = np.array(pt, dtype=np.float64)
    P_plane = P - np.dot(P, n) * n
    u_proj = np.dot(P_plane, u)
    v_proj = np.dot(P_plane, v)
    screen_x = int(center_x + u_proj * scale)
    screen_y = int(center_y - v_proj * scale)
    return screen_x, screen_y

# ============================================================
# RENDERING FUNCTIONS
# ============================================================
def draw_arrow(canvas, start, end, color, thickness=2, tip_len=15, tip_width=6):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = np.sqrt(dx*dx + dy*dy)
    if length < 1:
        return
    dx /= length
    dy /= length
    px = -dy
    py = dx
    base_x = end[0] - dx * tip_len
    base_y = end[1] - dy * tip_len
    p1 = (int(base_x + px * tip_width), int(base_y + py * tip_width))
    p2 = (int(base_x - px * tip_width), int(base_y - py * tip_width))
    cv2.line(canvas, start, end, color, thickness, cv2.LINE_AA)
    cv2.fillPoly(canvas, [np.array([end, p1, p2], dtype=np.int32)], color)

def draw_3d_axes(canvas, u, v, n):
    axes_3d = {
        "X": (((-AXIS_LENGTH, 0.0, 0.0), (AXIS_LENGTH, 0.0, 0.0)), (0, 0, 255)),          # Red
        "Y": (((0.0, -AXIS_LENGTH, 0.0), (0.0, AXIS_LENGTH, 0.0)), (0, 165, 255)),      # Orange-Yellow
        "Z": (((0.0, 0.0, -AXIS_LENGTH), (0.0, 0.0, AXIS_LENGTH)), (255, 0, 0))         # Blue
    }

    for name, ((start_pt, end_pt), color) in axes_3d.items():
        p1 = project_point_to_plane(start_pt, u, v, n)
        p2 = project_point_to_plane(end_pt, u, v, n)
        draw_arrow(canvas, p1, p2, color, thickness=2)
        offset = 15 if name == 'X' else (10 if name == 'Y' else 5)
        cv2.putText(canvas, f"+{name}", (p2[0] + offset, p2[1] - offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

def draw_viewport_gizmo(canvas, u, v, n):
    gizmo_center_x = WINDOW_WIDTH - 100
    gizmo_center_y = 120
    gizmo_len = 50

    axes = [
        ((1.0, 0.0, 0.0), "X", (0, 0, 255)),
        ((0.0, 1.0, 0.0), "Y", (0, 165, 255)),
        ((0.0, 0.0, 1.0), "Z", (255, 0, 0))
    ]

    cv2.circle(canvas, (gizmo_center_x, gizmo_center_y), 65, (30, 30, 30), -1)
    cv2.circle(canvas, (gizmo_center_x, gizmo_center_y), 65, (100, 100, 100), 1, cv2.LINE_AA)

    origin = (gizmo_center_x, gizmo_center_y)

    for axis_vec, label, color in axes:
        pt_screen = project_point_to_plane(
            axis_vec, u, v, n,
            center_x=gizmo_center_x,
            center_y=gizmo_center_y,
            scale=gizmo_len
        )
        cv2.line(canvas, origin, pt_screen, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, pt_screen, 4, color, -1, cv2.LINE_AA)
        text_x = pt_screen[0] + (10 if pt_screen[0] >= gizmo_center_x else -15)
        text_y = pt_screen[1] + (5 if pt_screen[1] >= gizmo_center_y else -5)
        cv2.putText(canvas, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

def draw_skeleton_part(canvas, points, connections, u, v, n, radius=3, thickness=2, is_hand=False, exclude_circle_indices=None):
    if not points:
        return
    if is_hand and all(p[0] == 0.0 and p[1] == 0.0 for p in points):
        return

    screen_points = [project_point_to_plane(p, u, v, n) for p in points]

    # Lines in black
    for j1, j2 in connections:
        if j1 < len(screen_points) and j2 < len(screen_points):
            cv2.line(canvas, screen_points[j1], screen_points[j2], (0, 0, 0), thickness, cv2.LINE_AA)

    # Dots in gray
    if exclude_circle_indices is None:
        exclude_circle_indices = set()
    for i, pt in enumerate(screen_points):
        if i not in exclude_circle_indices:
            cv2.circle(canvas, pt, radius, (128, 128, 128), -1, cv2.LINE_AA)

# ============================================================
# MAIN APPLICATION LOOP
# ============================================================
def main():
    json_path = choose_json()
    frames, fps = load_json(json_path)
    if not frames:
        print("Error: No animation frame content parsed.")
        return

    window_title = f'Skeleton 3D View - {json_path.name}'
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_title, WINDOW_WIDTH, WINDOW_HEIGHT)

    delay_ms = int(1000 / fps)
    frame_idx = 0
    total_frames = len(frames)

    azimuth = 0.0
    elevation = 0.0
    is_paused = False
    is_dragging = False
    prev_mouse_x = 0
    prev_mouse_y = 0

    POSE_EXCLUDE_CIRCLES = {17, 18, 19, 20, 21, 22}

    def on_mouse(event, x, y, flags, param):
        nonlocal azimuth, elevation, is_dragging, prev_mouse_x, prev_mouse_y

        if event == cv2.EVENT_LBUTTONDOWN or event == cv2.EVENT_RBUTTONDOWN:
            is_dragging = True
            prev_mouse_x = x
            prev_mouse_y = y

        elif event == cv2.EVENT_MOUSEMOVE and is_dragging:
            dx = x - prev_mouse_x
            dy = y - prev_mouse_y
            azimuth += dx * 0.5
            elevation = min(89.0, max(-89.0, elevation - dy * 0.5))
            prev_mouse_x = x
            prev_mouse_y = y

        elif event == cv2.EVENT_LBUTTONUP or event == cv2.EVENT_RBUTTONUP:
            is_dragging = False

        # Vertical scroll -> elevation (like Up/Down arrows, but smoother)
        elif event == cv2.EVENT_MOUSEWHEEL:
            # flags is positive for scroll up (away), negative for scroll down (towards)
            elevation = min(89.0, max(-89.0, elevation + flags * 0.5))

        # Horizontal scroll -> azimuth (like Left/Right arrows)
        elif event == cv2.EVENT_MOUSEHWHEEL:
            azimuth += flags * 0.5

    cv2.setMouseCallback(window_title, on_mouse)

    while True:
        if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
            print("Window closed by user.")
            break

        # White background
        canvas = np.full((WINDOW_HEIGHT, WINDOW_WIDTH, 3), 255, dtype=np.uint8)

        u, v, n = get_plane_basis(azimuth, elevation)

        draw_3d_axes(canvas, u, v, n)
        draw_viewport_gizmo(canvas, u, v, n)

        frame_data = frames[frame_idx]
        pose_points = get_points(frame_data, 'pose')
        draw_skeleton_part(canvas, pose_points, POSE_CONNECTIONS, u, v, n,
                           radius=4, thickness=2, exclude_circle_indices=POSE_EXCLUDE_CIRCLES)

        left_hand_points = get_points(frame_data, 'left_hand')
        draw_skeleton_part(canvas, left_hand_points, HAND_CONNECTIONS, u, v, n,
                           radius=2, thickness=1, is_hand=True)

        right_hand_points = get_points(frame_data, 'right_hand')
        draw_skeleton_part(canvas, right_hand_points, HAND_CONNECTIONS, u, v, n,
                           radius=2, thickness=1, is_hand=True)

        # HUD
        cv2.putText(canvas, f"Frame: {frame_idx}/{total_frames}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Normal (n): [{n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f}]", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 50, 50), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Az: {azimuth:.1f} | El: {elevation:.1f}", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 50, 50), 1, cv2.LINE_AA)

        status_text = "[PAUSED]" if is_paused else "[PLAYING]"
        status_color = (0, 0, 255) if is_paused else (0, 150, 0)
        cv2.putText(canvas, status_text, (10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)

        cv2.imshow(window_title, canvas)

        key = cv2.waitKeyEx(delay_ms)
        if key & 0xFF == ord('q') or key == 27:
            break

        if key & 0xFF == 32:
            is_paused = not is_paused

        # Arrow keys rotate the view
        if key in [2424832, 81, 65361]:    # LEFT
            azimuth -= 5.0
        elif key in [2555904, 83, 65363]:  # RIGHT
            azimuth += 5.0
        elif key in [2490368, 82, 65362]:  # UP
            elevation = min(89.0, elevation + 5.0)
        elif key in [2621440, 84, 65364]:  # DOWN
            elevation = max(-89.0, elevation - 5.0)

        if not is_paused:
            frame_idx = (frame_idx + 1) % total_frames

    cv2.destroyAllWindows()
    print("Application closed cleanly.")

if __name__ == '__main__':
    main()