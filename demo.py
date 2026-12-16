# Live webcam demo: shows the predicted ASL letter for the hand in frame.
import os
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import network
from features import load_normalization, normalize

MODEL = 'trained_model.json'
NORMALIZATION = 'normalization.json'
LANDMARKER = 'hand_landmarker.task'

for path, hint in [(LANDMARKER, 'download it, see README'), (MODEL, 'run train.py first'), (NORMALIZATION, 'run train.py first')]:
    if not os.path.exists(path):
        print(f"ERROR: '{path}' not found ({hint})")
        exit(1)

net = network.load(MODEL)
mean, std = load_normalization(NORMALIZATION)

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=LANDMARKER),
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
    running_mode=vision.RunningMode.IMAGE,
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam")
    exit(1)

# majority vote over the last 10 frames so the letter doesn't flicker
prediction_buffer = deque(maxlen=10)
print("Starting webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    detection_result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb))

    if detection_result.hand_landmarks:
        coords = []
        for landmark in detection_result.hand_landmarks[0]:
            coords.extend([landmark.x, landmark.y, landmark.z])
            x = int(landmark.x * frame.shape[1])
            y = int(landmark.y * frame.shape[0])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        x_live = np.array(coords, dtype=np.float64).reshape(63, 1)
        activations = net.feedforward(normalize(x_live, mean, std))

        prediction_buffer.append(int(np.argmax(activations)))
        smoothed_idx = int(np.argmax(np.bincount(list(prediction_buffer))))
        confidence = float(activations[smoothed_idx, 0]) * 100

        text = f"{chr(smoothed_idx + ord('A'))} ({confidence:.1f}%)"
        cv2.putText(frame, text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)

    cv2.imshow('ASL Live Demo', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
