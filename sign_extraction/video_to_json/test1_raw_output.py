import cv2
import json
import mediapipe as mp
import numpy as np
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
OUTPUT_JSON = str(OUTPUT_DIR / "test1_sign.json")


# ============================================================
# CONFIG
# ============================================================
TARGET_OUTPUT_FPS = 10
TARGET_PREVIEW_HEIGHT = 850

# ============================================================
# MEDIAPIPE
# ============================================================
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

holistic = mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise SystemExit(f"Error: Cannot open video file at {INPUT_VIDEO}")

video_fps = cap.get(cv2.CAP_PROP_FPS)
if video_fps <= 0:
    video_fps = 30.0

total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

H_OVER_W = (orig_h / orig_w) if orig_w > 0 else 1.0

if orig_h > 0:
    preview_scale = TARGET_PREVIEW_HEIGHT / float(orig_h)
    preview_w = int(orig_w * preview_scale)
    preview_h = TARGET_PREVIEW_HEIGHT
else:
    preview_w, preview_h = 480, 850


def vec3(x, y, z):
    return np.array([x, y, z], dtype=np.float64)


def empty_hand():
    return [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0} for _ in range(21)]


# ============================================================
# PASS 1: Collect all raw 2D landmarks + 3D Z + ratios
# ============================================================
raw_frames = []          # per-frame raw data (normalized coords, not scaled yet)
ratios = []              # dist_3d_xy / dist_2d, per valid frame
hip_norm_positions = []  # per-frame hip position in aspect-corrected normalized units
raw_frame_idx = 0

# Hand persistence (2D, in normalized aspect-corrected units)
prev_left_hand_2d = None
prev_left_wrist_2d = None
prev_right_hand_2d = None
prev_right_wrist_2d = None

# Hand Z persistence
prev_left_hand_z = None
prev_right_hand_z = None

print(f"Processing '{INPUT_VIDEO}' ({total_video_frames} frames @ {video_fps:.2f} FPS)")
print(f"h/w = {H_OVER_W:.4f}")

cv2.namedWindow("Video Feed", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Video Feed", preview_w, preview_h)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    timestamp = raw_frame_idx / video_fps
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = holistic.process(rgb)

    if (results.pose_world_landmarks is not None
            and results.pose_landmarks is not None):

        pose_world = results.pose_world_landmarks.landmark
        pose_norm  = results.pose_landmarks.landmark

        # ---- 3D hip center (for Z reference only) ----
        lhip_3d = vec3(pose_world[23].x, pose_world[23].y, pose_world[23].z)
        rhip_3d = vec3(pose_world[24].x, pose_world[24].y, pose_world[24].z)
        hip_center_3d = (lhip_3d + rhip_3d) / 2.0

        # ---- 2D hip center in aspect-corrected normalized units ----
        lhip_2d = (pose_norm[23].x, pose_norm[23].y * H_OVER_W)
        rhip_2d = (pose_norm[24].x, pose_norm[24].y * H_OVER_W)
        hip_2d = ((lhip_2d[0] + rhip_2d[0]) * 0.5,
                  (lhip_2d[1] + rhip_2d[1]) * 0.5)
        hip_norm_positions.append((hip_2d[0], hip_2d[1]))

        # ---- Ratio for constant scale ----
        lsho_2d = (pose_norm[11].x, pose_norm[11].y * H_OVER_W)
        dx2 = lsho_2d[0] - lhip_2d[0]
        dy2 = lsho_2d[1] - lhip_2d[1]
        dist_2d = float(np.sqrt(dx2*dx2 + dy2*dy2))

        lsho_3d = vec3(pose_world[11].x, pose_world[11].y, pose_world[11].z)
        d3 = lsho_3d - lhip_3d
        dist_3d_xy = float(np.sqrt(d3[0]*d3[0] + d3[1]*d3[1]))

        if dist_2d > 1e-6 and dist_3d_xy > 1e-6:
            ratios.append(dist_3d_xy / dist_2d)

        # ---- Raw 2D pose (aspect-corrected, NOT hip-centered, NOT scaled) ----
        pose_2d = []
        for lm in pose_norm:
            pose_2d.append({
                "x": float(lm.x),
                "y": float(lm.y * H_OVER_W),
                "visibility": float(lm.visibility)
            })

        # ---- Raw 3D Z pose (hip-centered so z stays stable) ----
        pose_3d_z = [float(-(lm.z - hip_center_3d[2])) for lm in pose_world]

        # ---- LEFT HAND ----
        cur_l_wrist_2d = (pose_norm[15].x, pose_norm[15].y * H_OVER_W)
        if results.left_hand_landmarks is not None:
            lh_2d = []
            for lm in results.left_hand_landmarks.landmark:
                lh_2d.append({"x": float(lm.x),
                              "y": float(lm.y * H_OVER_W),
                              "visibility": 1.0})
            prev_left_hand_2d = lh_2d
            prev_left_wrist_2d = cur_l_wrist_2d
        elif prev_left_hand_2d is not None:
            d = (cur_l_wrist_2d[0] - prev_left_wrist_2d[0],
                 cur_l_wrist_2d[1] - prev_left_wrist_2d[1])
            lh_2d = [{"x": lm["x"] + d[0], "y": lm["y"] + d[1], "visibility": 0.5}
                     for lm in prev_left_hand_2d]
        else:
            lh_2d = empty_hand()

        # Left hand Z from 3D
        if results.left_hand_landmarks is not None:
            hand = results.left_hand_landmarks.landmark
            pw_wrist = vec3(pose_world[15].x, pose_world[15].y, pose_world[15].z)
            pw_elbow = vec3(pose_world[13].x, pose_world[13].y, pose_world[13].z)
            forearm_len = np.linalg.norm(pw_wrist - pw_elbow)
            if forearm_len < 0.05:
                forearm_len = 0.25
            target_hand_scale = forearm_len * 0.75
            wrist_lm = hand[0]
            w_ref = vec3(wrist_lm.x, wrist_lm.y, wrist_lm.z)
            mcp_lm = hand[5]
            local_mcp_dist = np.linalg.norm(vec3(mcp_lm.x, mcp_lm.y, mcp_lm.z) - w_ref)
            if local_mcp_dist < 1e-4:
                local_mcp_dist = 1.0
            hand_metric_scale = (target_hand_scale / local_mcp_dist) * 0.45
            lh_z = []
            for lm in hand:
                wz = pw_wrist[2] + (lm.z - wrist_lm.z) * hand_metric_scale
                wz -= hip_center_3d[2]
                lh_z.append(float(-wz))
            prev_left_hand_z = lh_z
        elif prev_left_hand_z is not None:
            lh_z = prev_left_hand_z
        else:
            lh_z = [0.0] * 21

        # ---- RIGHT HAND ----
        cur_r_wrist_2d = (pose_norm[16].x, pose_norm[16].y * H_OVER_W)
        if results.right_hand_landmarks is not None:
            rh_2d = []
            for lm in results.right_hand_landmarks.landmark:
                rh_2d.append({"x": float(lm.x),
                              "y": float(lm.y * H_OVER_W),
                              "visibility": 1.0})
            prev_right_hand_2d = rh_2d
            prev_right_wrist_2d = cur_r_wrist_2d
        elif prev_right_hand_2d is not None:
            d = (cur_r_wrist_2d[0] - prev_right_wrist_2d[0],
                 cur_r_wrist_2d[1] - prev_right_wrist_2d[1])
            rh_2d = [{"x": lm["x"] + d[0], "y": lm["y"] + d[1], "visibility": 0.5}
                     for lm in prev_right_hand_2d]
        else:
            rh_2d = empty_hand()

        if results.right_hand_landmarks is not None:
            hand = results.right_hand_landmarks.landmark
            pw_wrist = vec3(pose_world[16].x, pose_world[16].y, pose_world[16].z)
            pw_elbow = vec3(pose_world[14].x, pose_world[14].y, pose_world[14].z)
            forearm_len = np.linalg.norm(pw_wrist - pw_elbow)
            if forearm_len < 0.05:
                forearm_len = 0.25
            target_hand_scale = forearm_len * 0.75
            wrist_lm = hand[0]
            w_ref = vec3(wrist_lm.x, wrist_lm.y, wrist_lm.z)
            mcp_lm = hand[5]
            local_mcp_dist = np.linalg.norm(vec3(mcp_lm.x, mcp_lm.y, mcp_lm.z) - w_ref)
            if local_mcp_dist < 1e-4:
                local_mcp_dist = 1.0
            hand_metric_scale = (target_hand_scale / local_mcp_dist) * 0.45
            rh_z = []
            for lm in hand:
                wz = pw_wrist[2] + (lm.z - wrist_lm.z) * hand_metric_scale
                wz -= hip_center_3d[2]
                rh_z.append(float(-wz))
            prev_right_hand_z = rh_z
        elif prev_right_hand_z is not None:
            rh_z = prev_right_hand_z
        else:
            rh_z = [0.0] * 21

        raw_frames.append({
            "timestamp_sec": timestamp,
            "pose_2d": pose_2d,
            "pose_3d_z": pose_3d_z,
            "left_hand_2d": lh_2d,
            "left_hand_z": lh_z,
            "right_hand_2d": rh_2d,
            "right_hand_z": rh_z,
        })

    if results.pose_landmarks:
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

    display = cv2.resize(frame, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
    cv2.imshow("Video Feed", display)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    raw_frame_idx += 1

cap.release()
cv2.destroyAllWindows()

# ============================================================
# CONSTANTS: scale + ONE fixed offset
# ============================================================
if ratios:
    CONSTANT_SCALE = float(np.median(ratios))
else:
    CONSTANT_SCALE = 2.5

# Fixed offset = median hip position (in scaled scene units)
hip_arr = np.array(hip_norm_positions)
OFFSET_X = float(np.median(hip_arr[:, 0]) * CONSTANT_SCALE)
OFFSET_Y = float(np.median(hip_arr[:, 1]) * CONSTANT_SCALE)

print(f"Collected {len(ratios)} ratios. CONSTANT_SCALE = {CONSTANT_SCALE:.4f} m/unit")
print(f"Fixed offset: OFFSET_X = {OFFSET_X:.4f}, OFFSET_Y = {OFFSET_Y:.4f}")

# ============================================================
# APPLY: scene_x = x * scale - OFFSET_X,  scene_y = -(y * scale) + OFFSET_Y
# ============================================================
frames_scene = []
for f in raw_frames:
    pose = []
    for i in range(33):
        xy = f["pose_2d"][i]
        pose.append({
            "x": xy["x"] * CONSTANT_SCALE - OFFSET_X,
            "y": -(xy["y"] * CONSTANT_SCALE) + OFFSET_Y,
            "z": f["pose_3d_z"][i],
            "visibility": xy["visibility"]
        })

    lh = []
    for i in range(21):
        xy = f["left_hand_2d"][i]
        lh.append({
            "x": xy["x"] * CONSTANT_SCALE - OFFSET_X,
            "y": -(xy["y"] * CONSTANT_SCALE) + OFFSET_Y,
            "z": f["left_hand_z"][i],
            "visibility": xy["visibility"]
        })

    rh = []
    for i in range(21):
        xy = f["right_hand_2d"][i]
        rh.append({
            "x": xy["x"] * CONSTANT_SCALE - OFFSET_X,
            "y": -(xy["y"] * CONSTANT_SCALE) + OFFSET_Y,
            "z": f["right_hand_z"][i],
            "visibility": xy["visibility"]
        })

    frames_scene.append({
        "timestamp_sec": f["timestamp_sec"],
        "landmarks": {"pose": pose, "left_hand": lh, "right_hand": rh}
    })

# ============================================================
# DOWNSAMPLE
# ============================================================
total_time = len(frames_scene) / video_fps if video_fps > 0 else 0
target_num_frames = int(np.round(total_time * TARGET_OUTPUT_FPS))

if len(frames_scene) > 0 and target_num_frames > 0:
    sampled_indices = np.linspace(0, len(frames_scene) - 1, target_num_frames, dtype=int)
    final_frames = []
    for out_idx, src_idx in enumerate(sampled_indices):
        final_frames.append({
            "frame_index": out_idx,
            "timestamp_sec": round(out_idx / TARGET_OUTPUT_FPS, 3),
            "landmarks": frames_scene[src_idx]["landmarks"]
        })
else:
    final_frames = []

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "constant_scale": CONSTANT_SCALE,
        "offset_x": OFFSET_X,
        "offset_y": OFFSET_Y,
        "h_over_w": H_OVER_W,
        "frames": final_frames
    }, f, indent=2)
print(f"Saved {len(final_frames)} frames to {OUTPUT_JSON}")
