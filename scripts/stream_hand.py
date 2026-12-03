import cv2
import mediapipe as mp
import json
import os
import socket
import time

# ==========================================
# AI MOTION CAPTURE
# REAL-TIME HAND STREAM (WEBCAM -> UDP)
# ==========================================

MODEL_PATH = "models/hand_landmarker.task"
CAMERA_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 640, 480
HOST, PORT = "127.0.0.1", 9000      # must match the Blender script
MIRROR_PREVIEW = False               # mirror the preview window only (data is NOT mirrored)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]
    points = [(int(l.x * width), int(l.y * height)) for l in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], (255, 0, 0), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)


# ==========================================
# CAMERA AND NETWORK
# ==========================================

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

if not cap.isOpened():
    raise RuntimeError("Unable to open the webcam (try CAMERA_INDEX = 1).")

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

print("===================================")
print("       AI MOTION CAPTURE")
print("       REAL-TIME HAND STREAM")
print("===================================")
print(f"Sending to {HOST}:{PORT} - press Q in the preview window to quit")

start = time.perf_counter()
last_ts = -1
frames = 0
sent = 0

# ==========================================
# MAIN LOOP
# ==========================================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter() - start

        # MediaPipe needs strictly increasing timestamps (ms)
        ts = int(now * 1000)
        if ts <= last_ts:
            ts = last_ts + 1
        last_ts = ts

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, ts)

        if result.hand_world_landmarks:
            world = result.hand_world_landmarks[0]
            label = None
            if result.handedness:
                label = result.handedness[0][0].category_name

            packet = {
                "t": round(now, 4),
                "hand": label,
                "p": [round(v, 5) for pt in world for v in (pt.x, pt.y, pt.z)]
            }
            sock.sendto(json.dumps(packet).encode("utf-8"), (HOST, PORT))
            sent += 1

        if result.hand_landmarks:
            draw_hand(frame, result.hand_landmarks[0])

        if MIRROR_PREVIEW:
            frame = cv2.flip(frame, 1)

        frames += 1
        fps = frames / max(now, 1e-6)
        cv2.putText(frame, f"FPS: {fps:.0f}  sent: {sent}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("AI Motion Capture - Hand (live)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
sock.close()
cv2.destroyAllWindows()

print(f"Frames: {frames} | Packets sent: {sent}")