"""
Extracts the landmarks of a sign from a video and returns them as JSON.

The video is sampled at FPS_TARGET, each frame goes through MediaPipe Holistic and Hands,
and the result is rebuilt in scene space with smoothed bones, fixed bone lengths and
filled-in hands.

Output: numbers are rounded to DECIMALS places and each frame is written on one line.
The body has 25 points (0-24): knees, ankles, heels and toes are not saved, because they
always hang straight down from the hips. meta.legs has the lengths to rebuild them.

Usage from another program:
    from main import extract, save_json
    data = extract("clip.mp4", source={"type": "captured_video", "video": "clip.mp4"})
    save_json(data, "clip.json")

Usage on its own:
    python main.py [video]
    Saves test_outputs/main_sign.json
"""
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np

from pathlib import Path

# ============================================================
# CONFIG
# ============================================================
FPS_TARGET     = 15          # JSON sampling/playback FPS
DECIMALS       = 5           # Decimal places of every number in the JSON
SAVED_POSE_POINTS = 25       # Body points 0-24 are saved; 25-32 (legs) are rebuilt from meta.legs
TEST_OUTPUT_DIR = Path(__file__).resolve().parent / "test_outputs"
FILTER_BONE_MIN_CUTOFF = 0.7
FILTER_BONE_BETA       = 1.0
ROOT_MIN_CUTOFF        = 1.0
ROOT_BETA              = 0.5
FINGER_MIN_CUTOFF      = 0.8
FINGER_BETA            = 2.0
FINGER_DEADBAND_DEG    = 3.0
PALM_DEADBAND_DEG      = 1.5
HIP_MED_WIN            = 7
HIP_DEADZONE           = 0.03
BLEND_FRAMES           = 12
LEG_TORSO_RATIO        = 0.85

HAND_POS_MIN_CUTOFF    = 0.6
HAND_POS_BETA          = 0.8
HAND_POS_DEADBAND      = 0.002

POSE_FINGER_CHAINS = [
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22)
]

HAND_BONE_CHAINS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20)
]

HAND_SCALE = 1.0


# ============================================================
# GENERAL HELPERS
# ============================================================
def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(3, dtype=np.float64)


def slerp_unit(a, b, t):
    ua, ub = unit(a), unit(b)
    if np.linalg.norm(ua) < 1e-9:
        return ub
    if np.linalg.norm(ub) < 1e-9:
        return ua

    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    if dot > 0.9995:
        return unit((1.0 - t) * ua + t * ub)

    if dot < -0.9995:
        perp = np.cross(ua, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(ua, np.array([0.0, 1.0, 0.0]))
        perp = unit(perp)
        return unit(np.cos(t * np.pi) * ua + np.sin(t * np.pi) * perp)

    th = np.arccos(dot)
    s = np.sin(th)
    return unit(
        np.sin((1.0 - t) * th) / s * ua +
        np.sin(t * th) / s * ub
    )


# ============================================================
# REST HAND
# ============================================================
DEFAULT_HAND_LEN = {
    1: .030, 2: .035, 3: .030, 4: .025,
    5: .085, 6: .040, 7: .028, 8: .022,
    9: .085, 10: .045, 11: .030, 12: .024,
    13: .080, 14: .040, 15: .028, 16: .022,
    17: .075, 18: .033, 19: .020, 20: .018
}

REST_FINGERS = [
    ([1, 2, 3, 4], +0.55, [10, 12, 12]),
    ([5, 6, 7, 8], +0.25, [12, 15, 15]),
    ([9, 10, 11, 12], 0.00, [15, 18, 18]),
    ([13, 14, 15, 16], -0.25, [18, 22, 22]),
    ([17, 18, 19, 20], -0.50, [22, 26, 26])
]


def rotation_from_down(target):
    a = np.array([0.0, -1.0, 0.0])
    b = unit(target)
    if np.linalg.norm(b) < 1e-9:
        return np.eye(3)

    c = float(np.dot(a, b))
    if c < -0.9999:
        return np.diag([1.0, -1.0, -1.0])

    v = np.cross(a, b)
    K = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ], dtype=np.float64)
    return np.eye(3) + K + (K @ K) * (1.0 / (1.0 + c))


def rest_hand(is_left, forearm_dir, wrist_pos, lengths):
    sx = 1.0 if is_left else -1.0
    dl = lambda c: lengths.get(c, DEFAULT_HAND_LEN[c] * HAND_SCALE)
    pts = np.zeros((21, 3))

    for idxs, zs, curls in REST_FINGERS:
        d = unit(np.array([0.05 * sx, -1.0, zs * 0.35]))
        pts[idxs[0]] = pts[0] + d * dl(idxs[0])
        cum = 0.0

        for k in range(1, 4):
            cum += np.radians(curls[k - 1])
            d = unit(np.array([
                -sx * np.sin(cum) * 0.6,
                -np.cos(cum),
                zs * 0.1 + np.sin(cum) * 0.4
            ]))
            pts[idxs[k]] = pts[idxs[k - 1]] + d * dl(idxs[k])

    return pts @ rotation_from_down(forearm_dir).T + wrist_pos


def median_hand_lengths(*lists):
    s = {}
    for lst in lists:
        for h in lst:
            if h is None:
                continue
            for p, c in HAND_BONE_CHAINS:
                s.setdefault(c, []).append(float(np.linalg.norm(h[c] - h[p])))
    return {c: float(np.median(v)) for c, v in s.items()}


def interpolate_hand_pts(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.zeros((21, 3))
    out[0] = (1 - t) * a[0] + t * b[0]

    for p, c in HAND_BONE_CHAINS:
        va, vb = a[c] - a[p], b[c] - b[p]
        out[c] = out[p] + slerp_unit(va, vb, t) * (
            (1 - t) * np.linalg.norm(va) + t * np.linalg.norm(vb)
        )
    return out


def fill_hands(raw, poses, wr, el, is_left, lengths):
    n = len(raw)
    valid = [i for i, h in enumerate(raw) if h is not None]
    rest = lambda i: rest_hand(is_left, poses[i][wr] - poses[i][el], poses[i][wr], lengths)

    if not valid:
        return [rest(i) for i in range(n)]

    first, last, B = valid[0], valid[-1], BLEND_FRAMES
    nxt, nv = [None] * n, None

    for i in range(n - 1, -1, -1):
        if raw[i] is not None:
            nv = i
        nxt[i] = nv

    out, prev_v = [None] * n, None

    for i in range(n):
        if raw[i] is not None:
            out[i] = np.asarray(raw[i], float)
            prev_v = i
            continue

        if i < first:
            t = float(np.clip((i - (first - B - 1)) / (B + 1.0), 0, 1))
            h = interpolate_hand_pts(rest(i), raw[first], t)
        elif i > last:
            t = float(np.clip((i - last) / (B + 1.0), 0, 1))
            h = interpolate_hand_pts(raw[last], rest(i), t)
        else:
            i0, i1 = prev_v, nxt[i]
            h = interpolate_hand_pts(raw[i0], raw[i1], (i - i0) / float(i1 - i0))

        out[i] = h - h[0] + poses[i][wr]

    return out


# ============================================================
# FILTERS
# ============================================================
class OneEuro:
    def __init__(self, mc, beta, dc=1.0):
        self.mc, self.beta, self.dc = mc, beta, dc
        self.x, self.dx, self.t = None, 0.0, None

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t = x, t
            return x

        dt = max(t - self.t, 1e-6)
        ad = 1.0 / (1.0 + (1.0 / (2 * np.pi * self.dc)) / dt)
        dxh = ad * ((x - self.x) / dt) + (1 - ad) * self.dx
        cut = self.mc + self.beta * abs(dxh)
        a = 1.0 / (1.0 + (1.0 / (2 * np.pi * cut)) / dt)
        xh = a * x + (1 - a) * self.x
        self.x, self.dx, self.t = xh, dxh, t
        return xh


class BoneDirSmoother:
    def __init__(self, mc, beta):
        self.mc, self.beta, self.state = mc, beta, {}

    def smooth(self, name, d, t):
        if name not in self.state:
            self.state[name] = tuple(OneEuro(self.mc, self.beta) for _ in range(3))
        fx, fy, fz = self.state[name]
        v = np.array([fx(d[0], t), fy(d[1], t), fz(d[2], t)])
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else d


class HandPosSmoother:
    """Smooths 3D landmark positions in wrist-relative coordinates before attaching to wrist."""
    def __init__(self, mc, beta, deadband):
        self.mc, self.beta, self.deadband = mc, beta, deadband
        self.filters = None
        self.held = None

    def __call__(self, pts_world, wrist_world, t):
        if pts_world is None:
            self.held = None
            return None

        pts = np.asarray(pts_world, dtype=np.float64)
        wr = np.asarray(wrist_world, dtype=np.float64)
        rel = pts - wr

        if self.filters is None:
            self.filters = [[OneEuro(self.mc, self.beta) for _ in range(3)] for _ in range(21)]
            self.held = rel.copy()
            return wr + rel

        # Reinitialize held positions after a None input, while retaining filters.
        if self.held is None:
            self.held = rel.copy()
            for j in range(21):
                for axis in range(3):
                    filt = self.filters[j][axis]
                    filt.x = float(rel[j, axis])
                    filt.dx = 0.0
                    filt.t = t
            return wr + rel

        out_rel = np.zeros((21, 3), dtype=np.float64)
        for j in range(21):
            fx, fy, fz = self.filters[j]
            sm = np.array([fx(rel[j, 0], t), fy(rel[j, 1], t), fz(rel[j, 2], t)])
            if np.linalg.norm(sm - self.held[j]) <= self.deadband:
                out_rel[j] = self.held[j]
            else:
                self.held[j] = sm
                out_rel[j] = sm
        return wr + out_rel


def follow(held, new, dead_rad):
    """Deadband follower: hold while the change is small, glide (no pop) when large."""
    if held is None:
        return new
    ang = float(np.arccos(np.clip(np.dot(held, new), -1.0, 1.0)))
    if ang <= dead_rad:
        return held
    return slerp_unit(held, new, (ang - dead_rad) / ang)


# ============================================================
# HAND SPACE
# ============================================================
def palm_basis_from(f, side):
    f = unit(f)
    n = np.cross(f, side)
    if np.linalg.norm(n) < 1e-9 or np.linalg.norm(f) < 1e-9:
        return None
    n = unit(n)
    s = np.cross(n, f)
    return np.stack([f, s, n], axis=1)


class HandSpace:
    def __init__(self, prefix):
        self.prefix = prefix
        self.palm = BoneDirSmoother(FILTER_BONE_MIN_CUTOFF, FILTER_BONE_BETA)
        self.loc_palm = BoneDirSmoother(0.4, 0.5)
        self.loc_fing = BoneDirSmoother(FINGER_MIN_CUTOFF, FINGER_BETA)
        self.held = {}

    def process(self, pts, t):
        if pts is None:
            return None

        raw = np.asarray(pts, float)
        if raw.shape != (21, 3) or not np.all(np.isfinite(raw)):
            return pts

        R_raw = palm_basis_from(raw[9] - raw[0], raw[17] - raw[5])
        if R_raw is None:
            return pts

        f_s = self.palm.smooth("f", unit(raw[9] - raw[0]), t)
        s_s = self.palm.smooth("s", unit(raw[17] - raw[5]), t)
        R_s = palm_basis_from(f_s, s_s)
        if R_s is None:
            R_s = R_raw

        res = np.zeros((21, 3))
        res[0] = raw[0]

        for p, c in HAND_BONE_CHAINS:
            v = raw[c] - raw[p]
            L = float(np.linalg.norm(v))
            if L < 1e-9:
                res[c] = res[p] + v
                continue

            d_local = R_raw.T @ (v / L)
            key = f"{self.prefix}_{p}_{c}"

            if p == 0:
                d_local = self.loc_palm.smooth(key, d_local, t)
                dead = PALM_DEADBAND_DEG
            else:
                d_local = self.loc_fing.smooth(key, d_local, t)
                dead = FINGER_DEADBAND_DEG

            d_local = follow(self.held.get(key), d_local, np.radians(dead))
            self.held[key] = d_local
            res[c] = res[p] + unit(R_s @ d_local) * L

        return res


# ============================================================
# MEDIAPIPE HAND MATCHING
# ============================================================
def match_hand_world(hh, res, used):
    if hh is None:
        return None

    ih_list = res.multi_hand_landmarks
    wh_list = res.multi_hand_world_landmarks
    if not ih_list or not wh_list:
        return None

    target = np.array([hh.landmark[0].x, hh.landmark[0].y])
    best, bd = None, float("inf")

    for i, ih in enumerate(ih_list):
        if i >= len(wh_list) or i in used:
            continue
        d = float(np.linalg.norm(np.array([ih.landmark[0].x, ih.landmark[0].y]) - target))
        if d < bd:
            bd, best = d, i

    if best is None or bd > 0.15:
        return None

    used.add(best)
    return [(lm.x, lm.y, lm.z) for lm in wh_list[best].landmark]


# ============================================================
# READ VIDEO AT TARGET FPS
# ============================================================
def select_video_frames(cap, video_fps, fps_target):
    """Yield (target_time, frame) for each target-FPS time point, using the video frame
    closest to it (ties go to the earlier frame), without keeping the whole video in memory."""
    if fps_target <= 0:
        raise ValueError("fps_target must be greater than zero.")

    prev = None
    k = 0
    index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t = index / video_fps
        index += 1

        while k / fps_target <= t:
            target_time = k / float(fps_target)
            if prev is not None and abs(prev[0] - target_time) <= abs(t - target_time):
                yield target_time, prev[1]
            else:
                yield target_time, frame
            k += 1

        prev = (t, frame)


def read_landmarks(video_path, fps_target, holistic, hand_world_model):
    """Run MediaPipe on the target-FPS frames of a video. Returns (buffer, aspect)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if video_fps <= 0:
        video_fps = 30.0

    buffer = []
    aspect = None
    total = 0
    detected_pose_count = 0

    try:
        for target_time, source_frame in select_video_frames(cap, video_fps, fps_target):
            if aspect is None:
                h, w = source_frame.shape[:2]
                aspect = w / h
            total += 1

            rgb = cv2.cvtColor(source_frame, cv2.COLOR_BGR2RGB)
            pose_result = holistic.process(rgb)
            hand_result = hand_world_model.process(rgb)

            used = set()
            left_world = match_hand_world(pose_result.left_hand_landmarks, hand_result, used)
            right_world = match_hand_world(pose_result.right_hand_landmarks, hand_result, used)

            if (pose_result.pose_landmarks is not None and
                    pose_result.pose_world_landmarks is not None):
                detected_pose_count += 1
                buffer.append({
                    "timestamp": float(target_time),
                    "screen": [(l.x, l.y, l.visibility)
                               for l in pose_result.pose_landmarks.landmark],
                    "world": [(l.x, l.y, l.z)
                              for l in pose_result.pose_world_landmarks.landmark],
                    "hand_l_world": left_world,
                    "hand_r_world": right_world
                })
    finally:
        cap.release()

    print(f"Selected {total} target-FPS frames; MediaPipe detected pose in {detected_pose_count}.")
    return buffer, aspect


# ============================================================
# SCENE-SPACE / JSON PROCESSING PIPELINE
# ============================================================
def build_json(buffer, aspect, fps_target, source):
    global HAND_SCALE

    if not buffer:
        raise ValueError("No valid pose frames to process.")

    def scr(s):
        return np.array([(s[0] - 0.5) * aspect, 0.5 - s[1]])

    N = len(buffer)
    times = [f["timestamp"] for f in buffer]

    ratios, sm_scr, hipmid_scr = [], [], []
    for f in buffer:
        s, w = f["screen"], f["world"]
        hm = (scr(s[23]) + scr(s[24])) / 2
        sm = (scr(s[11]) + scr(s[12])) / 2
        sm_scr.append(sm)
        hipmid_scr.append(hm)

        wl = np.hypot(
            (w[11][0] + w[12][0]) / 2 - (w[23][0] + w[24][0]) / 2,
            (w[11][1] + w[12][1]) / 2 - (w[23][1] + w[24][1]) / 2
        )
        if wl > 1e-4:
            ratios.append(np.linalg.norm(sm - hm) / wl)

    M2S = float(np.median(ratios)) if ratios else 1.0
    HAND_SCALE = M2S

    hip_y = float(np.median([h[1] for h in hipmid_scr]))
    torso = float(np.median([sm[1] for sm in sm_scr])) - hip_y
    if torso < 0.05:
        torso = float(np.median([
            np.linalg.norm(a - b) for a, b in zip(sm_scr, hipmid_scr)
        ]))

    half_hip = max(float(np.median([
        abs(scr(f["screen"][23])[0] - scr(f["screen"][24])[0])
        for f in buffer
    ])) / 2, 0.03)

    thigh = LEG_TORSO_RATIO * torso
    SIDE = 1.0 if float(np.median([
        scr(f["screen"][11])[0] - scr(f["screen"][12])[0]
        for f in buffer
    ])) > 0 else -1.0

    print(f"Meters->scene {M2S:.3f}, torso {torso:.3f}, left side is {'+X' if SIDE > 0 else '-X'}")

    # Hip base: median filter -> deadband follower -> light smoothing.
    hx = np.array([h[0] for h in hipmid_scr])
    half = HIP_MED_WIN // 2
    hx_med = np.array([
        np.median(hx[max(0, i - half): i + half + 1])
        for i in range(N)
    ])

    base, base_x = float(hx_med[0]), []
    for x in hx_med:
        d = x - base
        if abs(d) > HIP_DEADZONE:
            base = x - np.sign(d) * HIP_DEADZONE
        base_x.append(base)

    bsm = OneEuro(0.5, 0.0)
    base_x = [float(bsm(x, t)) for x, t in zip(base_x, times)]

    # Shoulder midpoint root (moves with the screen).
    rx = OneEuro(ROOT_MIN_CUTOFF, ROOT_BETA)
    ry = OneEuro(ROOT_MIN_CUTOFF, ROOT_BETA)
    roots = [np.array([rx(sm[0], t), ry(sm[1], t), 0.0])
             for sm, t in zip(sm_scr, times)]

    def build_upper(f):
        """Upper-body points keep real screen XY; depth comes from world landmarks."""
        s, w = f["screen"], f["world"]
        P = np.zeros((33, 3))
        sm_wz = (w[11][2] + w[12][2]) / 2
        for i in range(23):
            xy = scr(s[i])
            P[i] = [xy[0], xy[1], -(w[i][2] - sm_wz) * M2S]
        P[11, 2] = P[12, 2] = 0.0
        return P

    def upper_bones(P):
        b = {}

        def add(n, a, c):
            v = c - a
            L = float(np.linalg.norm(v))
            if L >= 1e-5:
                b[n] = (v / L, L)

        sm = (P[11] + P[12]) / 2
        add("clav_L", sm, P[11])
        add("clav_R", sm, P[12])
        add("upper_arm_L", P[11], P[13])
        add("forearm_L", P[13], P[15])
        add("upper_arm_R", P[12], P[14])
        add("forearm_R", P[14], P[16])
        add("head", sm, P[0])
        for i in range(1, 11):
            add(f"face_{i}", P[0], P[i])
        for p, c in POSE_FINGER_CHAINS:
            add(f"pose_finger_{c}", P[p], P[c])
        return b

    def rebuild(d, L, sm, hip_x):
        P = np.zeros((33, 3))
        P[11] = sm + d["clav_L"] * L["clav_L"]
        P[12] = sm + d["clav_R"] * L["clav_R"]
        P[13] = P[11] + d["upper_arm_L"] * L["upper_arm_L"]
        P[15] = P[13] + d["forearm_L"] * L["forearm_L"]
        P[14] = P[12] + d["upper_arm_R"] * L["upper_arm_R"]
        P[16] = P[14] + d["forearm_R"] * L["forearm_R"]
        P[0] = sm + d["head"] * L["head"]

        for i in range(1, 11):
            P[i] = P[0] + d[f"face_{i}"] * L[f"face_{i}"]
        for p, c in POSE_FINGER_CHAINS:
            P[c] = P[p] + d[f"pose_finger_{c}"] * L[f"pose_finger_{c}"]

        # Constant hips and legs on the horizontally following base.
        hm = np.array([hip_x, hip_y, 0.0])
        P[23] = hm + [SIDE * half_hip, 0, 0]
        P[24] = hm + [-SIDE * half_hip, 0, 0]

        for hip, k, a, ft in ((23, 25, 27, 31), (24, 26, 28, 32)):
            P[k] = P[hip] + [0, -thigh, 0]
            P[a] = P[k] + [0, -thigh, 0]
            P[ft] = P[a] + [0, -0.02, 0.15 * torso]

        P[29], P[30] = P[27].copy(), P[28].copy()
        return P

    def place_hand_world(hw, pose_pts, wr_idx):
        if hw is None:
            return None
        w = np.asarray(hw, float)
        if w.shape != (21, 3) or not np.all(np.isfinite(w)):
            return None
        rel = w - w[0]
        return np.stack([rel[:, 0], -rel[:, 1], -rel[:, 2]], axis=1) * M2S + pose_pts[wr_idx]

    # Build upper-body bones.
    raw_up = [build_upper(f) for f in buffer]
    all_b = [upper_bones(p) for p in raw_up]
    samples, first_dir = {}, {}

    for b in all_b:
        for n, (d, L) in b.items():
            samples.setdefault(n, []).append(L)
            first_dir.setdefault(n, d)

    med_len = {n: float(np.median(v)) for n, v in samples.items()}
    ps = BoneDirSmoother(FILTER_BONE_MIN_CUTOFF, FILTER_BONE_BETA)

    recon, rhl, rhr = [], [], []
    last = dict(first_dir)

    for i, bones in enumerate(all_b):
        t = times[i]
        sm = {}
        for n in med_len:
            if n in bones:
                last[n] = bones[n][0]
            sm[n] = ps.smooth(n, last[n], t)

        pp = rebuild(sm, med_len, roots[i], base_x[i])
        recon.append(pp)
        rhl.append(place_hand_world(buffer[i]["hand_l_world"], pp, 15))
        rhr.append(place_hand_world(buffer[i]["hand_r_world"], pp, 16))

    # Hand reconstruction and smoothing.
    hand_len = median_hand_lengths(rhl, rhr)
    fl = fill_hands(rhl, recon, 15, 13, True, hand_len)
    fr_ = fill_hands(rhr, recon, 16, 14, False, hand_len)

    hps_l = HandPosSmoother(HAND_POS_MIN_CUTOFF, HAND_POS_BETA, HAND_POS_DEADBAND)
    hps_r = HandPosSmoother(HAND_POS_MIN_CUTOFF, HAND_POS_BETA, HAND_POS_DEADBAND)
    hs_l, hs_r = HandSpace("left"), HandSpace("right")

    def pose_json(pts, vis):
        return [
            {"x": round(float(p[0]), DECIMALS), "y": round(float(p[1]), DECIMALS),
             "z": round(float(p[2]), DECIMALS), "visibility": round(float(vis[i]), DECIMALS)}
            for i, p in enumerate(pts[:SAVED_POSE_POINTS])
        ]

    def hand_json(pts, det):
        if pts is None:
            return [
                {"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0}
                for _ in range(21)
            ]
        v = 1.0 if det else 0.3
        return [
            {"x": round(float(p[0]), DECIMALS), "y": round(float(p[1]), DECIMALS),
             "z": round(float(p[2]), DECIMALS), "visibility": v}
            for p in pts
        ]

    final = []
    for k, pp in enumerate(recon):
        t = times[k]
        pos_l = hps_l(fl[k], pp[15], t)
        pos_r = hps_r(fr_[k], pp[16], t)
        hL = hs_l.process(pos_l, t)
        hR = hs_r.process(pos_r, t)

        vis = [float(buffer[k]["screen"][j][2]) for j in range(33)]
        for j in range(23, 33):
            vis[j] = 1.0

        final.append({
            "frame_index": k,
            "timestamp_sec": round(float(t), 4),
            "left_hand_detected": rhl[k] is not None,
            "right_hand_detected": rhr[k] is not None,
            "landmarks": {
                "pose": pose_json(pp, vis),
                "left_hand": hand_json(hL, rhl[k] is not None),
                "right_hand": hand_json(hR, rhr[k] is not None)
            }
        })

    p0 = final[0]["landmarks"]["pose"]
    same = ((p0[11]["x"] - p0[12]["x"]) * (p0[23]["x"] - p0[24]["x"])) > 0
    print("OK: Shoulder line and hip line parallel (no cross)." if same else "WARNING: Shoulders and hips cross!")
    print(f"Hip base moved {min(base_x):+.3f} .. {max(base_x):+.3f} (frame-height units)")

    def r(x):
        return round(float(x), DECIMALS)

    output_data = {
        "source": source,
        "meta": {
            "units": "frame_height",
            "axes": "x_right_y_up_z_toward_camera",
            "aspect": r(aspect),
            "capture_fps": fps_target,
            "meters_to_scene": r(M2S),
            "bone_lengths": {k: r(v) for k, v in med_len.items()},
            "hand_lengths": {k: r(v) for k, v in hand_len.items()},
            "legs": {
                "rule": "for each hip (23 left, 24 right): knee = hip - thigh on y, "
                        "ankle = knee - shin on y, heel = ankle, toe = ankle + foot",
                "thigh": r(thigh),
                "shin": r(thigh),
                "foot": [0.0, -0.02, r(0.15 * torso)]
            }
        },
        "frames": final
    }
    return output_data


# ============================================================
# PUBLIC FUNCTIONS
# ============================================================
def extract(video_path, fps_target=FPS_TARGET, source=None):
    """Return the sign JSON (as a dict) for one video.
    source: the JSON's "source" section, by default {"video": <video file name>}."""
    if source is None:
        source = {"video": Path(video_path).name}
    holistic = mp.solutions.holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    hand_world_model = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    try:
        buffer, aspect = read_landmarks(video_path, fps_target, holistic, hand_world_model)
    finally:
        holistic.close()
        hand_world_model.close()

    return build_json(buffer, aspect, fps_target, source)


def json_text(data):
    """Everything except the frames is indented; each frame is written on one line."""
    head = {k: v for k, v in data.items() if k != "frames"}
    text = json.dumps(head, indent=2, ensure_ascii=False)
    lines = [json.dumps(fr, ensure_ascii=False, separators=(",", ":")) for fr in data["frames"]]
    return text[:-2] + ',\n  "frames": [\n    ' + ",\n    ".join(lines) + "\n  ]\n}\n"


def save_json(data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            f.write(json_text(data))
        os.replace(temp_path, output_path)
    except Exception:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
        raise


def choose_video():
    """Video path from the command line, or from a file dialog that opens in the current folder."""
    if len(sys.argv) > 1:
        return sys.argv[1]

    import tkinter as tk
    from tkinter import filedialog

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


if __name__ == "__main__":
    video = Path(choose_video())
    output = TEST_OUTPUT_DIR / "main_sign.json"
    data = extract(video)
    save_json(data, output)
    print(f"Saved {len(data['frames'])} frames to: {output}")
