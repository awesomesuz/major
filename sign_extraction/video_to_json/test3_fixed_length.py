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
OUTPUT_JSON = str(OUTPUT_DIR / "test3_sign.json")


# ============================================================
# CONFIG
# ============================================================
TARGET_OUTPUT_FPS     = None
SCALE                 = 1.0
HAND_SCALE_MULT       = 1.0
SHOULDER_Z_DAMPEN     = 0.0
TARGET_PREVIEW_HEIGHT = 850

# ---- ANGLE SMOOTHING (bone-direction one-euro) ----
# Lower min_cutoff = smoother angles at rest.
# Higher beta = tracks fast motion better (less lag on gestures).
FILTER_BONE_MIN_CUTOFF = 0.7
FILTER_BONE_BETA       = 1.0

# ============================================================
# BONE DEFINITIONS
# ============================================================
HAND_CHAINS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
]
POSE_FINGER_CHAINS = [
    (15, 17), (15, 19), (15, 21),          # left hand (pose)
    (16, 18), (16, 20), (16, 22),          # right hand (pose)
]

# ============================================================
# OPEN & PROBE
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
# MEDIAPIPE
# ============================================================
mp_drawing  = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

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

    if results.pose_landmarks is not None:
        world = None
        if results.pose_world_landmarks is not None:
            world = [(lm.x, lm.y, lm.z) for lm in results.pose_world_landmarks.landmark]
        buffer.append({
            "timestamp": timestamp,
            "screen": [(lm.x, lm.y, lm.z, lm.visibility)
                       for lm in results.pose_landmarks.landmark],
            "world": world,
            "hand_l": ([(lm.x, lm.y, lm.z) for lm in results.left_hand_landmarks.landmark]
                       if results.left_hand_landmarks else None),
            "hand_r": ([(lm.x, lm.y, lm.z) for lm in results.right_hand_landmarks.landmark]
                       if results.right_hand_landmarks else None),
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

med_l_x = float(np.median(hip_l_x)) if hip_l_x else -0.05
med_r_x = float(np.median(hip_r_x)) if hip_r_x else  0.05
med_l_y = float(np.median(hip_l_y)) if hip_l_y else  0.0
med_r_y = float(np.median(hip_r_y)) if hip_r_y else  0.0
anchor_x = (med_l_x + med_r_x) / 2
anchor_y = (med_l_y + med_r_y) / 2

print(f"\nHip medians: L=({med_l_x:+.4f},{med_l_y:+.4f})  R=({med_r_x:+.4f},{med_r_y:+.4f})")
print(f"Anchor     : ({anchor_x:+.4f},{anchor_y:+.4f})")
if med_l_x * med_r_x > 0:
    print("WARNING: both hips same side — degenerate pose.")
else:
    print("✓ L/R sides look correct. No twist.")

# ============================================================
# RAW POSE BUILDERS  (returning vectors)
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

    for i in range(25, 33):
        P[i] = [0.0, 0.0, 0.0]
    return P

def place_hand_raw(hand, pose_pts, wrist_idx):
    if hand is None:
        return None
    w = pose_pts[wrist_idx]
    h0 = hand[0]
    h0x = (h0[0] - 0.5) * ASPECT * SCALE * HAND_SCALE_MULT
    h0y = (0.5 - h0[1]) * SCALE * HAND_SCALE_MULT
    dx = w[0] - h0x
    dy = w[1] - h0y
    pts = np.zeros((21, 3), dtype=np.float64)
    for i, (hx, hy, hz) in enumerate(hand):
        pts[i] = [
            (hx - 0.5) * ASPECT * SCALE * HAND_SCALE_MULT + dx,
            (0.5 - hy) * SCALE * HAND_SCALE_MULT + dy,
            w[2] - (hz - h0[2]) * SCALE * HAND_SCALE_MULT,
        ]
    return pts

# ============================================================
# BONE EXTRACTION
# ============================================================
def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(3)

def extract_bones(P, hL, hR):
    bones = {}
    def add(name, a, b):
        v = b - a
        L = float(np.linalg.norm(v))
        if L < 1e-5:
            return
        bones[name] = (v / L, L)

    hip_mid = (P[23] + P[24]) / 2
    sh_mid  = (P[11] + P[12]) / 2

    add('spine',      hip_mid, sh_mid)
    add('hip_L',      hip_mid, P[23])
    add('hip_R',      hip_mid, P[24])
    add('clav_L',     sh_mid, P[11])
    add('clav_R',     sh_mid, P[12])
    add('upper_arm_L', P[11], P[13])
    add('forearm_L',   P[13], P[15])
    add('upper_arm_R', P[12], P[14])
    add('forearm_R',   P[14], P[16])
    add('head',       sh_mid, P[0])
    for i in range(1, 11):
        add(f'face_{i}', P[0], P[i])
    for p, c in POSE_FINGER_CHAINS:
        add(f'pose_finger_{c}', P[p], P[c])

    if hL is not None:
        for p, c in HAND_CHAINS:
            add(f'handL_{p}_{c}', hL[p], hL[c])
    if hR is not None:
        for p, c in HAND_CHAINS:
            add(f'handR_{p}_{c}', hR[p], hR[c])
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

# ============================================================
# BONE DIRECTION SMOOTHER
# ============================================================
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

# ============================================================
# FK RECONSTRUCTION (fixed bone lengths)
# ============================================================
def reconstruct_pose(dirs, lengths, anchor):
    P = [np.zeros(3) for _ in range(33)]
    hip_mid = np.array([anchor[0], anchor[1], 0.0])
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

    for i in range(25, 33):
        P[i] = np.zeros(3)
    return P

def reconstruct_hand(dirs, lengths, prefix, wrist):
    pts = [np.zeros(3) for _ in range(21)]
    pts[0] = wrist
    for p, c in HAND_CHAINS:
        name = f'{prefix}_{p}_{c}'
        if name not in dirs or name not in lengths:
            return None
        pts[c] = pts[p] + dirs[name] * lengths[name]
    return pts

# ============================================================
# STEP A — build raw positions
# ============================================================
raw_frames = []
for f in buffer:
    pose_pts = build_raw_pose(f)
    hL = place_hand_raw(f["hand_l"], pose_pts, 15)
    hR = place_hand_raw(f["hand_r"], pose_pts, 16)
    raw_frames.append((f["timestamp"], pose_pts, hL, hR))

# ============================================================
# STEP B — extract bones, compute median lengths + stability
# ============================================================
all_bones = [extract_bones(p, hL, hR) for (_, p, hL, hR) in raw_frames]

length_samples = {}
for b in all_bones:
    for name, (d, L) in b.items():
        length_samples.setdefault(name, []).append(L)
median_lengths = {name: float(np.median(vals)) for name, vals in length_samples.items()}

print("\n=== BONE LENGTH STABILITY  (CV = std/mean; lower = more rigid) ===")
worst = sorted(length_samples.items(),
               key=lambda kv: -float(np.std(kv[1]) / max(np.mean(kv[1]), 1e-9)))[:10]
for name, vals in worst:
    cv = float(np.std(vals) / max(np.mean(vals), 1e-9))
    print(f"  {name:<20s}  median={np.median(vals):.4f}  CV={cv*100:5.2f}%")

# ============================================================
# STEP C — smooth directions + FK reconstruct
# ============================================================
smoother = BoneDirSmoother(FILTER_BONE_MIN_CUTOFF, FILTER_BONE_BETA)
prev_hand_L = None
prev_hand_R = None
all_out = []

for i, bones in enumerate(all_bones):
    t = raw_frames[i][0]
    f = buffer[i]

    smoothed = {name: smoother.smooth(name, d, t) for name, (d, L) in bones.items()}

    has_l = any(n.startswith('handL_') for n in bones)
    has_r = any(n.startswith('handR_') for n in bones)

    if has_l:
        prev_hand_L = {k: v for k, v in smoothed.items() if k.startswith('handL_')}
    elif prev_hand_L:
        smoothed.update(prev_hand_L)

    if has_r:
        prev_hand_R = {k: v for k, v in smoothed.items() if k.startswith('handR_')}
    elif prev_hand_R:
        smoothed.update(prev_hand_R)

    pose_pts = reconstruct_pose(smoothed, median_lengths, (anchor_x, anchor_y))
    hL = reconstruct_hand(smoothed, median_lengths, 'handL', pose_pts[15]) if prev_hand_L else None
    hR = reconstruct_hand(smoothed, median_lengths, 'handR', pose_pts[16]) if prev_hand_R else None

    # pose visibility from raw
    vis = [float(f["screen"][k][3]) if k < len(f["screen"]) else 1.0 for k in range(33)]
    for k in range(25, 33):
        vis[k] = 0.0

    all_out.append((t, pose_pts, hL, hR, vis, has_l, has_r))

# ============================================================
# JSON SERIALIZATION
# ============================================================
def pose_to_json(pts, vis):
    return [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
             "visibility": float(vis[i])} for i, p in enumerate(pts)]

def hand_to_json(pts, visible, fallback):
    if pts is None:
        return [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0} for _ in range(21)]
    v = 1.0 if visible else (0.5 if fallback else 0.0)
    return [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2]),
             "visibility": v} for p in pts]

json_frames_pre = []
for k, (t, pose_pts, hL, hR, vis, has_l, has_r) in enumerate(all_out):
    json_frames_pre.append({
        "timestamp_sec": round(float(t), 4),
        "landmarks": {
            "pose":       pose_to_json(pose_pts, vis),
            "left_hand":  hand_to_json(hL, has_l, prev_hand_L is not None),
            "right_hand": hand_to_json(hR, has_r, prev_hand_R is not None),
        },
    })

# ============================================================
# TIME-BASED DOWNSAMPLE
# ============================================================
final_frames = []
if json_frames_pre:
    if TARGET_OUTPUT_FPS is None:
        for k, fr in enumerate(json_frames_pre):
            final_frames.append({"frame_index": k,
                                 "timestamp_sec": fr["timestamp_sec"],
                                 "landmarks": fr["landmarks"]})
    else:
        times = np.array([fr["timestamp_sec"] for fr in json_frames_pre])
        duration = float(times[-1])
        n = int(np.floor(duration * TARGET_OUTPUT_FPS)) + 1
        for k in range(n):
            t_target = k / TARGET_OUTPUT_FPS
            idx = int(np.argmin(np.abs(times - t_target)))
            final_frames.append({
                "frame_index": k,
                "timestamp_sec": round(t_target, 4),
                "source_timestamp_sec": round(float(times[idx]), 4),
                "landmarks": json_frames_pre[idx]["landmarks"],
            })

# ============================================================
# DIAGNOSTICS
# ============================================================
detected  = len(buffer)
miss_rate = ((raw_frame_idx - detected) / raw_frame_idx * 100) if raw_frame_idx else 0
print(f"\n=== SUMMARY ===")
print(f"Source frames  : {raw_frame_idx}")
print(f"Pose detected  : {detected} ({detected/raw_frame_idx*100:.1f}%)")
print(f"Pose missed    : {miss_rate:.1f}%")
print(f"Output frames  : {len(final_frames)}")

if final_frames:
    p0 = final_frames[0]["landmarks"]["pose"]
    pN = final_frames[-1]["landmarks"]["pose"]
    print(f"Hip x (first/last): {(p0[23]['x']+p0[24]['x'])/2:+.4f} / {(pN[23]['x']+pN[24]['x'])/2:+.4f}")

    # angle jitter metric: std of consecutive-frame direction change per bone
    print("\n=== ANGLE JITTER (std of Δdirection per frame, millirad) ===")
    def angle_between(a, b):
        return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))
    for bone in ['upper_arm_L', 'forearm_L', 'upper_arm_R', 'forearm_R']:
        # Frame-to-frame direction change of each arm bone in the final output
        diffs = []
        prev = None
        for fr in final_frames:
            P = np.array([[lm["x"], lm["y"], lm["z"]] for lm in fr["landmarks"]["pose"]])
            if bone.startswith('upper_arm_L'):
                v = unit(P[13] - P[11])
            elif bone.startswith('forearm_L'):
                v = unit(P[15] - P[13])
            elif bone.startswith('upper_arm_R'):
                v = unit(P[14] - P[12])
            else:
                v = unit(P[16] - P[14])
            if prev is not None:
                diffs.append(angle_between(prev, v))
            prev = v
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
                        "filter_bone": {"min_cutoff": FILTER_BONE_MIN_CUTOFF,
                                        "beta":       FILTER_BONE_BETA},
                        "bone_lengths": median_lengths}}, f, indent=2)

print(f"Saved {len(final_frames)} frames to {OUTPUT_JSON}")