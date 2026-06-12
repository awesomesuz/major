import cv2
import time
import numpy as np

cap = cv2.VideoCapture(0)
cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)

TARGET_FPS = 15
FRAME_TIME = 1.0 / TARGET_FPS

while True:
    loop_start = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    #DRAW HERE
    cv2.putText(frame, "Camera App for Landmarks Detection", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    

    win_rect = cv2.getWindowImageRect("Camera")
    win_w, win_h = win_rect[2], win_rect[3]
    if win_w > 0 and win_h > 0:
        h, w = frame.shape[:2]
        scale = min(win_w / w, win_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h))
        canvas = np.full((win_h, win_w, 3), 255, dtype=np.uint8)
        x_offset = (win_w - new_w) // 2
        y_offset = (win_h - new_h) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
        display = canvas
    else:
        display = frame

    cv2.imshow("Camera", display)

    elapsed = time.time() - loop_start
    sleep_time = FRAME_TIME - elapsed
    if sleep_time > 0:
        time.sleep(sleep_time)

    if cv2.waitKey(1) & 0xFF == 27:
        break
    if cv2.getWindowProperty("Camera", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()