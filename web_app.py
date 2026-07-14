"""Local browser UI for the sign-language recognition model.

Run with: python web_app.py
Then visit: http://127.0.0.1:5000
"""
from __future__ import annotations

import csv
import itertools
import math
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, render_template, request

from model import KeyPointClassifier


BASE_DIR = Path(__file__).resolve().parent
LABELS_FILE = BASE_DIR / "model" / "keypoint_classifier" / "keypoint_classifier_label.csv"

app = Flask(__name__)

with LABELS_FILE.open(encoding="utf-8-sig") as labels_file:
    LABELS = [row[0] for row in csv.reader(labels_file) if row]

# MediaPipe Hands and the TFLite interpreter are shared resources. Locking keeps
# predictions reliable when the browser sends a new image before the prior request
# has completed.
hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)
classifier = KeyPointClassifier(
    model_path=str(BASE_DIR / "model" / "keypoint_classifier" / "keypoint_classifier.tflite")
)
inference_lock = threading.Lock()


def preprocess_landmarks(points: list[list[int]]) -> list[float]:
    """Match the pairwise-distance preprocessing used by the existing app."""
    distances = [math.dist(first, second) for first, second in itertools.combinations(points, 2)]
    scale = max(distances) if distances and max(distances) > 0 else 1.0
    return [distance / scale for distance in distances]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ready", labels=LABELS)


@app.post("/api/predict")
def predict():
    image_file = request.files.get("image")
    if image_file is None:
        return jsonify(error="Send a JPEG image in the 'image' field."), 400

    raw_image = np.frombuffer(image_file.read(), dtype=np.uint8)
    image = cv2.imdecode(raw_image, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="The supplied image could not be decoded."), 400

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with inference_lock:
        result = hands.process(rgb_image)
        if not result.multi_hand_landmarks:
            return jsonify(detected=False, sign=None, confidence=0, landmarks=[])

        hand_landmarks = result.multi_hand_landmarks[0]
        height, width = image.shape[:2]
        points = [
            [min(int(point.x * width), width - 1), min(int(point.y * height), height - 1)]
            for point in hand_landmarks.landmark
        ]
        probabilities = classifier.predict(preprocess_landmarks(points))

    sign_index = int(np.argmax(probabilities))
    return jsonify(
        detected=True,
        sign=LABELS[sign_index] if sign_index < len(LABELS) else str(sign_index),
        confidence=round(float(probabilities[sign_index]) * 100, 1),
        handedness=result.multi_handedness[0].classification[0].label,
        landmarks=[[round(point.x, 5), round(point.y, 5)] for point in hand_landmarks.landmark],
    )


if __name__ == "__main__":
    # Use 127.0.0.1 so the camera data stays on this computer.
    app.run(host="127.0.0.1", port=5000, debug=False)
