import cv2, json, mediapipe as mp, numpy as np
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog


def choose_video():
    """Video path from the command line, or from a file dialog that opens in the current folder."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select a video",
        initialdir=str(Path.cwd()),
        filetypes=[("Videos", "*.mp4 *.m4v *.mov *.avi *.mkv *.webm"), ("All files", "*.*")]
    )
    root.destroy()
    if not path:
        raise SystemExit("No video selected.")
    return path


INPUT_VIDEO = choose_video()
OUTPUT_DIR = Path(__file__).resolve().parent / "test_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_JSON = str(OUTPUT_DIR / "test2_sign.json")


# ============================================================
# CONFIG
# ============================================================
TARGET_OUTPUT_FPS     = None
SCALE                 = 1.0
SHOULDER_Z_DAMPEN     = 0.0
TARGET_PREVIEW_HEIGHT = 850
LEG_VIS_THRESHOLD     = 0.5

# ---- ANGLE SMOOTHING (bone-direction one-euro) ----
FILTER_BONE_MIN_CUTOFF = 0.7
FILTER_BONE_BETA       = 1.0

# Frames used to ease between the rest hand and a real detection.
# Set very large to interpolate across the whole leading/trailing gap.
BLEND_FRAMES = 12

# ============================================================
# BONE DEFINITIONS
# ============================================================
POSE_FINGER_CHAINS = [
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
]

HAND_BONE_CHAINS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(3, dtype=np.float64)


def slerp_unit(a, b, t):
    ua = unit(a)
    ub = unit(b)
    if np.linalg.norm(ua) < 1e-9:
        return ub
    if np.linalg.norm(ub) < 1e-9:
        return ua
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    if dot > 0.9995:
        return unit((1.0 - t) * ua + t * ub)
    if dot < -0.9995:
        perp = np.cross(ua, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(ua, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        perp = unit(perp)
        return unit(np.cos(t * np.pi) * ua + np.sin(t * np.pi) * perp)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    w1 = np.sin((1.0 - t) * theta) / sin_theta
    w2 = np.sin(t * theta) / sin_theta
    return unit(w1 * ua + w2 * ub)


# ============================================================
# OPEN & PROBE VIDEO
# ============================================================
cap = cv2.VideoCapture(INPUT_VIDEO)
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
preview_h        = TARGET_PREVIEW_HEIGHT
preview_w        = int(round(preview_h * ASPECT))

print(f"Source: {PROBE_W}x{PROBE_H} @ {video_fps:.2f} fps ({total_vid_frames} frames)")
print(f"ASPECT={ASPECT:.4f}  SCALE={SCALE}  SHOULDER_Z_DAMPEN={SHOULDER_Z_DAMPEN}")


# ============================================================
# REST HAND (relaxed, hanging, used when no hand is detected)
# ============================================================
# Default segment lengths per child landmark (scene units). Replaced by
# medians measured from real detections whenever any exist.
DEFAULT_HAND_LEN = {}
for _c, _l in {
    1: .030, 2: .035, 3: .030, 4: .025,
    5: .085, 6: .040, 7: .028, 8: .022,
    9: .085, 10: .045, 11: .030, 12: .024,
    13: .080, 14: .040, 15: .028, 16: .022,
    17: .075, 18: .033, 19: .020, 20: .018,
}.items():
    DEFAULT_HAND_LEN[_c] = _l * SCALE

# (landmark indices, z spread, curl degrees per joint)
# Hand hangs down (-Y), fingers lightly curled, thumb forward (+Z).
REST_FINGERS = [
    ([1, 2, 3, 4],      +0.55, [10, 12, 12]),
    ([5, 6, 7, 8],      +0.25, [12, 15, 15]),
    ([9, 10, 11, 12],    0.00, [15, 18, 18]),
    ([13, 14, 15, 16],  -0.25, [18, 22, 22]),
    ([17, 18, 19, 20],  -0.50, [22, 26, 26]),
]


def rotation_from_down(target):
    """Rotation matrix taking (0,-1,0) onto the target direction."""
    a = np.array([0.0, -1.0, 0.0])
    b = unit(target)
    if np.linalg.norm(b) < 1e-9:
        return np.eye(3)
    c = float(np.dot(a, b))
    if c < -0.9999:                      # forearm points straight up
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(a, b)
    K = np.array([[0, -v[2], v[1]],
                  [v[2], 0, -v[0]],
                  [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3) + K + (K @ K) * (1.0 / (1.0 + c))


def rest_hand(is_left, forearm_dir, wrist_pos, lengths):
    """21-point relaxed hand oriented along the forearm, wrist at wrist_pos."""
    sx = 1.0 if is_left else -1.0
    pts = np.zeros((21, 3), dtype=np.float64)
    for idxs, zs, curls in REST_FINGERS:
        L0 = lengths.get(idxs[0], DEFAULT_HAND_LEN[idxs[0]])
        d = unit(np.array([0.05 * sx, -1.0, zs * 0.35]))
        pts[idxs[0]] = pts[0] + d * L0
        cum = 0.0
        for k in range(1, 4):
            cum += np.radians(curls[k - 1])
            d = unit(np.array([
                -sx * np.sin(cum) * 0.6,
                -np.cos(cum),
                zs * 0.1 + np.sin(cum) * 0.4,
            ]))
            c = idxs[k]
            pts[c] = pts[idxs[k - 1]] + d * lengths.get(c, DEFAULT_HAND_LEN[c])
    R = rotation_from_down(forearm_dir)
    return pts @ R.T + wrist_pos


def median_hand_lengths(*hand_lists):
    samples = {}
    for lst in hand_lists:
        for h in lst:
            if h is None:
                continue
            for p, c in HAND_BONE_CHAINS:
                samples.setdefault(c, []).append(float(np.linalg.norm(h[c] - h[p])))
    return {c: float(np.median(v)) for c, v in samples.items()}


def interpolate_hand_pts(pts_a, pts_b, t):
    """Interpolate 21 hand points using per-bone slerp + length lerp."""
    a = np.asarray(pts_a, dtype=np.float64)
    b = np.asarray(pts_b, dtype=np.float64)
    out = np.zeros((21, 3), dtype=np.float64)
    out[0] = (1.0 - t) * a[0] + t * b[0]
    for parent, child in HAND_BONE_CHAINS:
        va = a[child] - a[parent]
        vb = b[child] - b[parent]
        la = float(np.linalg.norm(va))
        lb = float(np.linalg.norm(vb))
        out[child] = out[parent] + slerp_unit(va, vb, t) * ((1.0 - t) * la + t * lb)
    return out


def fill_hands(raw_list, pose_list, wrist_idx, elbow_idx, is_left, lengths):
    """
    Returns a list of 21x3 hands for every frame.
      - detected frames: kept as is
      - leading gap:  rest hand eases into the first detection
      - trailing gap: last detection eases back to the rest hand
      - middle gaps:  bone-slerp between neighbouring detections
    All filled hands are re-anchored to the CURRENT frame's wrist.
    """
    n = len(raw_list)
    valid = [i for i, h in enumerate(raw_list) if h is not None]

    def rest(i):
        P = pose_list[i]
        return rest_hand(is_left, P[wrist_idx] - P[elbow_idx], P[wrist_idx], lengths)

    if not valid:
        return [rest(i) for i in range(n)]

    first, last = valid[0], valid[-1]
    B = BLEND_FRAMES

    nxt = [None] * n
    nv = None
    for i in range(n - 1, -1, -1):
        if raw_list[i] is not None:
            nv = i
        nxt[i] = nv

    out = [None] * n
    prev_v = None
    for i in range(n):
        if raw_list[i] is not None:
            out[i] = np.asarray(raw_list[i], dtype=np.float64)
            prev_v = i
            continue
        if i < first:
            t = float(np.clip((i - (first - B - 1)) / (B + 1.0), 0.0, 1.0))
            h = interpolate_hand_pts(rest(i), raw_list[first], t)
        elif i > last:
            t = float(np.clip((i - last) / (B + 1.0), 0.0, 1.0))
            h = interpolate_hand_pts(raw_list[last], rest(i), t)
        else:
            i0, i1 = prev_v, nxt[i]
            h = interpolate_hand_pts(raw_list[i0], raw_list[i1], (i - i0) / float(i1 - i0))
        out[i] = h - h[0] + pose_list[i][wrist_idx]
    return out


# ============================================================
# MEDIAPIPE
# ============================================================
mp_drawing  = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic
mp_hands    = mp.solutions.hands
holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

hand_world_model = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


def match_hand_world(holistic_hand, hands_result, used=None):
    if holistic_hand is None:
        return None

    image_hands = hands_result.multi_hand_landmarks
    world_hands = hands_result.multi_hand_world_landmarks
    if not image_hands or not world_hands:
        return None

    target = np.array([holistic_hand.landmark[0].x,
                       holistic_hand.landmark[0].y], dtype=np.float64)

    best_idx = None
    best_dist = float('inf')
    for idx, image_hand in enumerate(image_hands):
        if idx >= len(world_hands):
            continue
        if used is not None and idx in used:
            continue
        wrist = np.array([image_hand.landmark[0].x,
                          image_hand.landmark[0].y], dtype=np.float64)
        dist = float(np.linalg.norm(wrist - target))
        if dist < best_dist:
            best_dist = dist
            best_idx = idx

    if best_idx is None or best_dist > 0.15:
        return None
    if used is not None:
        used.add(best_idx)

    return [(lm.x, lm.y, lm.z) for lm in world_hands[best_idx].landmark]


# ============================================================
# PASS 1 — buffer raw MediaPipe results
# ============================================================
buffer = []
raw_frame_idx = 0

cv2.namedWindow("Extraction Feed", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Extraction Feed", preview_w, preview_h)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    timestamp = raw_frame_idx / video_fps
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = holistic.process(rgb)
    hand_world_results = hand_world_model.process(rgb)

    used_world = set()
    left_hand_world = match_hand_world(results.left_hand_landmarks, hand_world_results, used_world)
    right_hand_world = match_hand_world(results.right_hand_landmarks, hand_world_results, used_world)

    if results.pose_landmarks is not None:
        world = None
        if results.pose_world_landmarks is not None:
            world = [(lm.x, lm.y, lm.z) for lm in results.pose_world_landmarks.landmark]
        buffer.append({
            "timestamp": timestamp,
            "screen": [(lm.x, lm.y, lm.z, lm.visibility)
                       for lm in results.pose_landmarks.landmark],
            "world": world,
            "hand_l_screen": ([(lm.x, lm.y, lm.z)
                               for lm in results.left_hand_landmarks.landmark]
                              if results.left_hand_landmarks else None),
            "hand_r_screen": ([(lm.x, lm.y, lm.z)
                               for lm in results.right_hand_landmarks.landmark]
                              if results.right_hand_landmarks else None),
            "hand_l_world": left_hand_world,
            "hand_r_world": right_hand_world,
        })

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

    cv2.imshow("Extraction Feed",
               cv2.resize(frame, (preview_w, preview_h), interpolation=cv2.INTER_AREA))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    raw_frame_idx += 1

cap.release()
cv2.destroyAllWindows()
holistic.close()
hand_world_model.close()

if not buffer:
    raise SystemExit("No pose detected in any frame — nothing to export.")

# ============================================================
# HIP ANCHORS (per-hip medians, no L/R twist)
# ============================================================
hip_l_x, hip_r_x, hip_l_y, hip_r_y = [], [], [], []
for f in buffer:
    s = f["screen"]
    hip_l_x.append((s[23][0] - 0.5) * ASPECT * SCALE)
    hip_r_x.append((s[24][0] - 0.5) * ASPECT * SCALE)
    hip_l_y.append((0.5 - s[23][1]) * SCALE)
    hip_r_y.append((0.5 - s[24][1]) * SCALE)

med_l_x = float(np.median(hip_l_x))
med_r_x = float(np.median(hip_r_x))
med_l_y = float(np.median(hip_l_y))
med_r_y = float(np.median(hip_r_y))
anchor_x = (med_l_x + med_r_x) / 2
anchor_y = (med_l_y + med_r_y) / 2

print(f"\nHip medians: L=({med_l_x:+.4f},{med_l_y:+.4f})  R=({med_r_x:+.4f},{med_r_y:+.4f})")
print(f"Anchor     : ({anchor_x:+.4f},{anchor_y:+.4f})")
if med_l_x * med_r_x > 0:
    print("WARNING: both hips same side — degenerate pose.")
else:
    print("✓ L/R sides look correct. No twist.")

left_world_count = sum(f["hand_l_world"] is not None for f in buffer)
right_world_count = sum(f["hand_r_world"] is not None for f in buffer)
print(f"3D hand-world matches: left={left_world_count}, "
      f"right={right_world_count} / {len(buffer)} pose frames")

# ============================================================
# HELPERS & PER-FRAME HIP-RELATIVE LEG COORDINATE SYSTEM
# ============================================================
def build_leg_frame(hip_l, hip_r, sh_mid):
    hip_span = hip_r - hip_l
    x_axis = unit(hip_span)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    hip_mid = (hip_l + hip_r) * 0.5
    torso_down = unit(hip_mid - sh_mid)
    if np.linalg.norm(torso_down) < 1e-6:
        torso_down = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    y_down = torso_down - np.dot(torso_down, x_axis) * x_axis
    y_down = unit(y_down)
    if np.linalg.norm(y_down) < 1e-6:
        y_down = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    z_axis = unit(np.cross(x_axis, y_down))
    if np.linalg.norm(z_axis) < 1e-6:
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    y_down = unit(np.cross(z_axis, x_axis))
    return x_axis, y_down, z_axis


def screen_to_scene_pt(lm_tuple):
    return np.array([
        (lm_tuple[0] - 0.5) * ASPECT * SCALE,
        (0.5 - lm_tuple[1]) * SCALE,
        0.0,
    ], dtype=np.float64)


def extract_leg_raw_points(f, hip_l, hip_r, sh_mid):
    x_axis, y_down, z_axis = build_leg_frame(hip_l, hip_r, sh_mid)
    screen = f["screen"]
    world = f["world"]

    default_thigh = 0.24 * SCALE
    default_calf  = 0.24 * SCALE
    default_foot  = 0.09 * SCALE

    def leg_side_points(hip_pt, knee_idx, ankle_idx, foot_idx, side_sign):
        s_k = screen[knee_idx]
        s_a = screen[ankle_idx]
        s_f = screen[foot_idx]

        vis_ok = (float(s_k[3]) >= LEG_VIS_THRESHOLD
                  and float(s_a[3]) >= LEG_VIS_THRESHOLD)

        if vis_ok:
            pt_k = screen_to_scene_pt(s_k)
            pt_a = screen_to_scene_pt(s_a)
            pt_f = screen_to_scene_pt(s_f) if float(s_f[3]) >= LEG_VIS_THRESHOLD else None

            if world is not None:
                hip_w_idx = 23 if side_sign < 0 else 24
                w_hip = np.array(world[hip_w_idx], dtype=np.float64)
                w_k = np.array(world[knee_idx], dtype=np.float64)
                w_a = np.array(world[ankle_idx], dtype=np.float64)
                pt_k[2] = hip_pt[2] - (w_k[2] - w_hip[2]) * SCALE
                pt_a[2] = pt_k[2] - (w_a[2] - w_k[2]) * SCALE
                if pt_f is not None:
                    w_f = np.array(world[foot_idx], dtype=np.float64)
                    pt_f[2] = pt_a[2] - (w_f[2] - w_a[2]) * SCALE

            v_hk = pt_k - hip_pt
            dx_k = np.dot(v_hk, x_axis)
            dy_k = max(0.05 * SCALE, np.dot(v_hk, y_down))
            dz_k = np.dot(v_hk, z_axis)
            knee_pos = hip_pt + x_axis * dx_k + y_down * dy_k + z_axis * dz_k

            v_ka = pt_a - pt_k
            dx_a = np.dot(v_ka, x_axis)
            dy_a = max(0.05 * SCALE, np.dot(v_ka, y_down))
            dz_a = np.dot(v_ka, z_axis)
            ankle_pos = knee_pos + x_axis * dx_a + y_down * dy_a + z_axis * dz_a

            if pt_f is not None:
                v_af = pt_f - pt_a
                dx_f = np.dot(v_af, x_axis)
                dy_f = np.dot(v_af, y_down)
                dz_f = max(0.02 * SCALE, np.dot(v_af, z_axis))
                foot_pos = ankle_pos + x_axis * dx_f + y_down * dy_f + z_axis * dz_f
            else:
                foot_pos = ankle_pos + y_down * (default_foot * 0.5) + z_axis * (default_foot * 0.8)

            return knee_pos, ankle_pos, foot_pos

        knee_pos  = hip_pt + y_down * default_thigh
        ankle_pos = knee_pos + y_down * default_calf
        foot_pos  = ankle_pos + y_down * (default_foot * 0.4) + z_axis * (default_foot * 0.9)
        return knee_pos, ankle_pos, foot_pos

    lk, la, lf = leg_side_points(hip_l, 25, 27, 31, side_sign=-1.0)
    rk, ra, rf = leg_side_points(hip_r, 26, 28, 32, side_sign=+1.0)
    return lk, la, lf, rk, ra, rf


# ============================================================
# RAW POSE BUILDERS
# ============================================================
def build_raw_pose(f):
    screen = f["screen"]
    world  = f["world"]
    P = np.zeros((33, 3), dtype=np.float64)
    for i, (sx, sy, sz, vis) in enumerate(screen):
        P[i] = [(sx - 0.5) * ASPECT * SCALE, (0.5 - sy) * SCALE, 0.0]

    P[23] = [med_l_x, med_l_y, 0.0]
    P[24] = [med_r_x, med_r_y, 0.0]

    if world is not None:
        sh_mid_wz = (world[11][2] + world[12][2]) / 2.0
        P[11, 2] = -(world[11][2] - sh_mid_wz) * SCALE * SHOULDER_Z_DAMPEN
        P[12, 2] = -(world[12][2] - sh_mid_wz) * SCALE * SHOULDER_Z_DAMPEN
        for sh, el, wr in [(11, 13, 15), (12, 14, 16)]:
            P[el, 2] = P[sh, 2] - (world[el][2] - world[sh][2]) * SCALE
            P[wr, 2] = P[el, 2] - (world[wr][2] - world[el][2]) * SCALE
        for wr_idx, indices in [(15, [17, 19, 21]), (16, [18, 20, 22])]:
            for h in indices:
                P[h, 2] = P[wr_idx, 2] - (world[h][2] - world[wr_idx][2]) * SCALE
        for i in range(11):
            P[i, 2] = -(world[i][2] - sh_mid_wz) * SCALE

    sh_mid = (P[11] + P[12]) * 0.5
    lk, la, lf, rk, ra, rf = extract_leg_raw_points(f, P[23], P[24], sh_mid)
    P[25], P[27], P[31] = lk, la, lf
    P[26], P[28], P[32] = rk, ra, rf

    P[29] = P[27].copy()
    P[30] = P[28].copy()
    return P


def place_hand_hybrid(hand_screen, hand_world, pose_pts, wrist_idx):
    if hand_screen is None:
        return None

    image_pts = np.asarray(hand_screen, dtype=np.float64)
    if image_pts.shape[0] != 21:
        return None

    relative_world_z = np.zeros(21, dtype=np.float64)
    if hand_world is not None:
        world_pts = np.asarray(hand_world, dtype=np.float64)
        if world_pts.shape[0] == 21 and world_pts.shape[1] >= 3:
            candidate_z = world_pts[:, 2] - world_pts[0, 2]
            if np.all(np.isfinite(candidate_z)):
                relative_world_z = candidate_z

    wrist = np.asarray(pose_pts[wrist_idx], dtype=np.float64)

    image_x = (image_pts[:, 0] - 0.5) * ASPECT * SCALE
    image_y = (0.5 - image_pts[:, 1]) * SCALE
    dx = wrist[0] - image_x[0]
    dy = wrist[1] - image_y[0]

    pts = np.zeros((21, 3), dtype=np.float64)
    pts[:, 0] = image_x + dx
    pts[:, 1] = image_y + dy
    pts[:, 2] = wrist[2] - relative_world_z * SCALE
    return pts


# ============================================================
# BONE EXTRACTION
# ============================================================
def extract_bones(P):
    bones = {}
    def add(name, a, b):
        v = b - a
        L = float(np.linalg.norm(v))
        if L < 1e-5:
            return
        bones[name] = (v / L, L)

    hip_mid = (P[23] + P[24]) / 2
    sh_mid  = (P[11] + P[12]) / 2

    add('spine',       hip_mid, sh_mid)
    add('hip_L',       hip_mid, P[23])
    add('hip_R',       hip_mid, P[24])
    add('clav_L',      sh_mid, P[11])
    add('clav_R',      sh_mid, P[12])
    add('upper_arm_L', P[11], P[13])
    add('forearm_L',   P[13], P[15])
    add('upper_arm_R', P[12], P[14])
    add('forearm_R',   P[14], P[16])
    add('head',        sh_mid, P[0])

    add('thigh_L', P[23], P[25])
    add('calf_L',  P[25], P[27])
    add('foot_L',  P[27], P[31])
    add('thigh_R', P[24], P[26])
    add('calf_R',  P[26], P[28])
    add('foot_R',  P[28], P[32])

    for i in range(1, 11):
        add(f'face_{i}', P[0], P[i])
    for p, c in POSE_FINGER_CHAINS:
        add(f'pose_finger_{c}', P[p], P[c])

    return bones


# ============================================================
# ONE-EURO (1D)
# ============================================================
class OneEuro:
    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self.x_prev     = None
        self.dx_prev    = 0.0
        self.t_prev     = None
    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-6)
        a_d = 1.0 / (1.0 + (1.0 / (2*np.pi*self.d_cutoff)) / dt)
        dx  = (x - self.x_prev) / dt
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2*np.pi*cutoff)) / dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class BoneDirSmoother:
    def __init__(self, min_cutoff, beta):
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.state = {}
    def smooth(self, name, d, t):
        if name not in self.state:
            self.state[name] = (OneEuro(self.min_cutoff, self.beta),
                                OneEuro(self.min_cutoff, self.beta),
                                OneEuro(self.min_cutoff, self.beta))
        fx, fy, fz = self.state[name]
        v = np.array([fx(d[0], t), fy(d[1], t), fz(d[2], t)])
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else d


def smooth_hand_3d_directions(hand_pts, smoother, hand_prefix, timestamp):
    if hand_pts is None:
        return None

    raw = np.asarray(hand_pts, dtype=np.float64)
    if raw.shape != (21, 3) or not np.all(np.isfinite(raw)):
        return hand_pts

    result = np.zeros((21, 3), dtype=np.float64)
    result[0] = raw[0]

    for parent, child in HAND_BONE_CHAINS:
        raw_vector = raw[child] - raw[parent]
        current_length = float(np.linalg.norm(raw_vector))

        if current_length < 1e-9:
            result[child] = result[parent] + raw_vector
            continue

        raw_direction = raw_vector / current_length
        smooth_direction = smoother.smooth(
            f"{hand_prefix}_{parent}_{child}", raw_direction, timestamp
        )
        result[child] = result[parent] + smooth_direction * current_length

    return result


# ============================================================
# FK RECONSTRUCTION (body + hip-relative legs)
# ============================================================
def reconstruct_pose(dirs, lengths, anchor):
    P = [np.zeros(3, dtype=np.float64) for _ in range(33)]
    hip_mid = np.array([anchor[0], anchor[1], 0.0], dtype=np.float64)
    P[23] = hip_mid + dirs['hip_L'] * lengths['hip_L']
    P[24] = hip_mid + dirs['hip_R'] * lengths['hip_R']

    sh_mid = hip_mid + dirs['spine'] * lengths['spine']
    P[11] = sh_mid + dirs['clav_L'] * lengths['clav_L']
    P[12] = sh_mid + dirs['clav_R'] * lengths['clav_R']
    P[13] = P[11] + dirs['upper_arm_L'] * lengths['upper_arm_L']
    P[15] = P[13] + dirs['forearm_L']   * lengths['forearm_L']
    P[14] = P[12] + dirs['upper_arm_R'] * lengths['upper_arm_R']
    P[16] = P[14] + dirs['forearm_R']   * lengths['forearm_R']

    P[0] = sh_mid + dirs['head'] * lengths['head']
    for i in range(1, 11):
        P[i] = P[0] + dirs[f'face_{i}'] * lengths[f'face_{i}']
    for p, c in POSE_FINGER_CHAINS:
        P[c] = P[p] + dirs[f'pose_finger_{c}'] * lengths[f'pose_finger_{c}']

    P[25] = P[23] + dirs['thigh_L'] * lengths['thigh_L']
    P[27] = P[25] + dirs['calf_L']  * lengths['calf_L']
    P[31] = P[27] + dirs['foot_L']  * lengths['foot_L']

    P[26] = P[24] + dirs['thigh_R'] * lengths['thigh_R']
    P[28] = P[26] + dirs['calf_R']  * lengths['calf_R']
    P[32] = P[28] + dirs['foot_R']  * lengths['foot_R']

    P[29] = P[27].copy()
    P[30] = P[28].copy()
    return P


# ============================================================
# STEP A — raw pose positions + raw hand coordinates
# ============================================================
raw_frames = []
for f in buffer:
    pose_pts = build_raw_pose(f)
    raw_frames.append((
        f["timestamp"], pose_pts,
        f["hand_l_screen"], f["hand_l_world"],
        f["hand_r_screen"], f["hand_r_world"],
    ))

# ============================================================
# STEP B — bones, median lengths, stability
# ============================================================
all_bones = [extract_bones(p) for (_, p, *_hand_data) in raw_frames]

length_samples = {}
first_known_dir = {}
for b in all_bones:
    for name, (d, L) in b.items():
        length_samples.setdefault(name, []).append(L)
        first_known_dir.setdefault(name, d)
median_lengths = {name: float(np.median(vals)) for name, vals in length_samples.items()}

print("\n=== BONE LENGTH STABILITY  (CV = std/mean; lower = more rigid) ===")
worst = sorted(length_samples.items(),
               key=lambda kv: -float(np.std(kv[1]) / max(np.mean(kv[1]), 1e-9)))[:10]
for name, vals in worst:
    cv = float(np.std(vals) / max(np.mean(vals), 1e-9))
    print(f"  {name:<20s}  median={np.median(vals):.4f}  CV={cv*100:5.2f}%")

# ============================================================
# STEP C — smooth/reconstruct body, fill hands, smooth hands
# ============================================================
pose_smoother   = BoneDirSmoother(FILTER_BONE_MIN_CUTOFF, FILTER_BONE_BETA)
hand_l_smoother = BoneDirSmoother(FILTER_BONE_MIN_CUTOFF, FILTER_BONE_BETA)
hand_r_smoother = BoneDirSmoother(FILTER_BONE_MIN_CUTOFF, FILTER_BONE_BETA)

reconstructed_poses = []
raw_hybrid_l_list = []
raw_hybrid_r_list = []
last_dirs = dict(first_known_dir)   # fallback for bones missing in a frame

for i, bones in enumerate(all_bones):
    t = raw_frames[i][0]
    smoothed = {}
    for name in median_lengths:
        if name in bones:
            direction = bones[name][0]
            last_dirs[name] = direction
        else:
            direction = last_dirs[name]
        smoothed[name] = pose_smoother.smooth(name, direction, t)

    pose_pts = reconstruct_pose(smoothed, median_lengths, (anchor_x, anchor_y))
    reconstructed_poses.append(pose_pts)

    raw_hybrid_l_list.append(place_hand_hybrid(raw_frames[i][2], raw_frames[i][3], pose_pts, 15))
    raw_hybrid_r_list.append(place_hand_hybrid(raw_frames[i][4], raw_frames[i][5], pose_pts, 16))

hand_lengths = median_hand_lengths(raw_hybrid_l_list, raw_hybrid_r_list)
filled_l_list = fill_hands(raw_hybrid_l_list, reconstructed_poses, 15, 13, True,  hand_lengths)
filled_r_list = fill_hands(raw_hybrid_r_list, reconstructed_poses, 16, 14, False, hand_lengths)

all_out = []
for i, pose_pts in enumerate(reconstructed_poses):
    t = raw_frames[i][0]
    f = buffer[i]

    hL = smooth_hand_3d_directions(filled_l_list[i], hand_l_smoother, "left", t)
    hR = smooth_hand_3d_directions(filled_r_list[i], hand_r_smoother, "right", t)
    has_l = raw_hybrid_l_list[i] is not None
    has_r = raw_hybrid_r_list[i] is not None

    vis = [float(f["screen"][k][3]) if k < len(f["screen"]) else 1.0 for k in range(33)]
    for k in range(25, 33):
        vis[k] = max(vis[k], 0.5)

    all_out.append((t, pose_pts, hL, hR, vis, has_l, has_r))

# ============================================================
# JSON SERIALIZATION
# ============================================================
def pose_to_json(pts, vis):
    return [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
             "visibility": float(vis[i])} for i, p in enumerate(pts)]

def hand_to_json(pts, detected):
    if pts is None:
        return [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0} for _ in range(21)]
    v = 1.0 if detected else 0.3
    return [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
             "visibility": v} for p in pts]

json_frames_pre = []
for k, (t, pose_pts, hL, hR, vis, has_l, has_r) in enumerate(all_out):
    json_frames_pre.append({
        "timestamp_sec": round(float(t), 4),
        "left_hand_detected": bool(has_l),
        "right_hand_detected": bool(has_r),
        "landmarks": {
            "pose":       pose_to_json(pose_pts, vis),
            "left_hand":  hand_to_json(hL, has_l),
            "right_hand": hand_to_json(hR, has_r),
        },
    })

# ============================================================
# TIME-BASED DOWNSAMPLE
# ============================================================
final_frames = []
if json_frames_pre:
    if TARGET_OUTPUT_FPS is None:
        for k, fr in enumerate(json_frames_pre):
            final_frames.append({"frame_index": k, **fr})
    else:
        times = np.array([fr["timestamp_sec"] for fr in json_frames_pre])
        duration = float(times[-1])
        n = int(np.floor(duration * TARGET_OUTPUT_FPS)) + 1
        for k in range(n):
            t_target = k / TARGET_OUTPUT_FPS
            idx = int(np.argmin(np.abs(times - t_target)))
            src = json_frames_pre[idx]
            final_frames.append({
                "frame_index": k,
                "timestamp_sec": round(t_target, 4),
                "source_timestamp_sec": round(float(times[idx]), 4),
                "left_hand_detected": src["left_hand_detected"],
                "right_hand_detected": src["right_hand_detected"],
                "landmarks": src["landmarks"],
            })

# ============================================================
# DIAGNOSTICS
# ============================================================
detected  = len(buffer)
miss_rate = ((raw_frame_idx - detected) / raw_frame_idx * 100) if raw_frame_idx else 0
print(f"\n=== SUMMARY ===")
print(f"Source frames  : {raw_frame_idx}")
if raw_frame_idx:
    print(f"Pose detected  : {detected} ({detected/raw_frame_idx*100:.1f}%)")
print(f"Pose missed    : {miss_rate:.1f}%")
print(f"Output frames  : {len(final_frames)}")
print(f"Left hand real : {sum(x[5] for x in all_out)} / {len(all_out)} frames")
print(f"Right hand real: {sum(x[6] for x in all_out)} / {len(all_out)} frames")

if final_frames:
    p0 = final_frames[0]["landmarks"]["pose"]
    pN = final_frames[-1]["landmarks"]["pose"]
    print(f"Hip x (first/last): {(p0[23]['x']+p0[24]['x'])/2:+.4f} / {(pN[23]['x']+pN[24]['x'])/2:+.4f}")

    print("\n=== ANGLE JITTER (std of Δdirection per frame, millirad) ===")
    def angle_between(a, b):
        return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))
    bone_pairs = {
        'upper_arm_L': (11, 13), 'forearm_L': (13, 15),
        'upper_arm_R': (12, 14), 'forearm_R': (14, 16),
        'thigh_L': (23, 25),     'calf_L': (25, 27),
        'thigh_R': (24, 26),     'calf_R': (26, 28),
    }
    for bone, (a_i, b_i) in bone_pairs.items():
        diffs = []
        prev = None
        for fr in final_frames:
            P = np.array([[lm["x"], lm["y"], lm["z"]] for lm in fr["landmarks"]["pose"]])
            v = unit(P[b_i] - P[a_i])
            if prev is not None:
                diffs.append(angle_between(prev, v))
            prev = v
        if diffs:
            print(f"  {bone:<14s}  {np.std(diffs)*1000:6.2f} mrad   ({np.degrees(np.std(diffs)):.2f}°)")

    print("\n=== L/R TWIST CHECK ===")
    if p0[11]["x"] * p0[23]["x"] > 0:
        print("✓ Left shoulder & left hip on same side — no twist.")
    else:
        print("✗ Left shoulder & left hip on OPPOSITE sides — twisted!")

print("===============\n")

# ============================================================
# SAVE
# ============================================================
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump({"frames": final_frames,
               "meta": {"anchor_hip_xy": [anchor_x, anchor_y],
                        "hip_L_xy": [med_l_x, med_l_y],
                        "hip_R_xy": [med_r_x, med_r_y],
                        "aspect": ASPECT,
                        "scale": SCALE,
                        "blend_frames": BLEND_FRAMES,
                        "filter_bone": {"min_cutoff": FILTER_BONE_MIN_CUTOFF,
                                        "beta":       FILTER_BONE_BETA},
                        "bone_lengths": median_lengths,
                        "hand_lengths": hand_lengths}}, f, indent=2)

print(f"Saved {len(final_frames)} frames to {OUTPUT_JSON}")