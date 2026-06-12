import cv2
import numpy as np
import json

FINGER_NAMES  = ["thumb", "index", "middle", "ring", "pinky"]
KNUCKLE_LINE  = ["index", "middle", "ring", "pinky"]


def to_pixel(pt, w, h):
    return (int(pt[0] * w), int(pt[1] * h))


def draw_skeleton_half(canvas, annotation):
    """Draw keypoints and connections on a canvas that is half the original size."""
    h, w = canvas.shape[:2]

    def tp(pt):
        return to_pixel(pt, w, h)

    # ----- Head (green) -----
    head = annotation["head"]
    head_pts = {}
    for name, pt in head.items():
        if pt[2] == 0:
            continue
        px = tp(pt)
        head_pts[name] = px
        cv2.circle(canvas, px, 3, (0, 200, 0), -1)
        cv2.putText(canvas, name, (px[0] + 5, px[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)

    head_connections = [
        ("forehead", "nose"), ("nose", "chin"),
        ("forehead", "left_ear"), ("forehead", "right_ear"),
        ("left_ear", "chin"), ("right_ear", "chin")
    ]
    for a, b in head_connections:
        if a in head_pts and b in head_pts:
            cv2.line(canvas, head_pts[a], head_pts[b], (0, 200, 0), 1)

    # ----- Arms and hands -----
    for side, color in [("right", (255, 0, 0)), ("left", (0, 0, 255))]:
        arm = annotation[side]

        shoulder = tp(arm["shoulder"]) if arm["shoulder"][2] else None
        elbow    = tp(arm["elbow"])    if arm["elbow"][2]    else None
        wrist    = tp(arm["wrist"])    if arm["wrist"][2]    else None

        # Draw arm chain: shoulder → elbow → wrist
        for pt in [shoulder, elbow, wrist]:
            if pt:
                cv2.circle(canvas, pt, 4, color, -1)

        if shoulder and elbow:
            cv2.line(canvas, shoulder, elbow, color, 2)
        if elbow and wrist:
            cv2.line(canvas, elbow, wrist, color, 2)

        # Draw fingers
        fingers = arm["fingers"]
        knuckle_pts = []

        for finger_name in FINGER_NAMES:
            joints = fingers[finger_name]

            # Build pixel positions, None if invisible
            pts = []
            for joint in joints:
                if joint[2] == 0:
                    pts.append(None)
                else:
                    px = tp(joint)
                    pts.append(px)
                    cv2.circle(canvas, px, 2, color, -1)

            # Draw chain: wrist → [0] → [1] → [2] → [3]
            prev = wrist
            for pt in pts:
                if prev and pt:
                    cv2.line(canvas, prev, pt, color, 1)
                prev = pt

            # Collect base joint for knuckle line (skip thumb)
            if finger_name in KNUCKLE_LINE and pts[0]:
                knuckle_pts.append(pts[0])

        # Draw knuckle line across index, middle, ring, pinky bases
        for i in range(len(knuckle_pts) - 1):
            cv2.line(canvas, knuckle_pts[i], knuckle_pts[i + 1], color, 1)

    return canvas


def main():
    with open("working_format_for_joints.json", "r") as f:
        anno = json.load(f)

    new_w = anno["width"] // 2
    new_h = anno["height"] // 2
    canvas = np.ones((new_h, new_w, 3), dtype=np.uint8) * 255

    result = draw_skeleton_half(canvas, anno)

    cv2.namedWindow("Skeleton Preview", cv2.WINDOW_NORMAL)
    cv2.imshow("Skeleton Preview", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
