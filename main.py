import cv2
import mediapipe as mp
import time

from ear_calculator import compute_ear
from blink_detector import BlinkDetector
from fatigue_engine import FatigueEngine

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

import urllib.request
import os

model_path = "face_landmarker.task"
if not os.path.exists(model_path):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        model_path
    )

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

blink_detector = BlinkDetector(ear_threshold=0.21, consec_frames=2)
fatigue_engine = FatigueEngine(window_seconds=60)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera error")
    exit()

start_time = time.time()

with FaceLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = landmarker.detect(mp_image)

        ear_avg = 0.0

        if results.face_landmarks:
            landmarks = [(int(lm.x * w), int(lm.y * h))
                         for lm in results.face_landmarks[0]]

            left_ear = compute_ear(landmarks, LEFT_EYE)
            right_ear = compute_ear(landmarks, RIGHT_EYE)
            ear_avg = (left_ear + right_ear) / 2.0

            blink = blink_detector.update(ear_avg)

            if blink:
                fatigue_engine.record_blink()
                print("BLINK DETECTED")

        blink_rate = fatigue_engine.get_blink_rate()

        if time.time() - start_time < 10:
            state = "CALIBRATING"
        else:
            state = fatigue_engine.get_state()

        print(f"EAR: {ear_avg:.2f}, Rate: {blink_rate}, State: {state}")

        cv2.putText(frame, f"EAR: {ear_avg:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        cv2.putText(frame, f"Blinks/min: {blink_rate}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        cv2.putText(frame, f"State: {state}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        if state == "FATIGUE":
            cv2.putText(frame, "WARNING: FATIGUE DETECTED", (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

        elif state == "STRAIN":
            cv2.putText(frame, "WARNING: EYE STRAIN", (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)

        cv2.imshow("Fatigue Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()