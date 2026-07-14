from __future__ import annotations

import csv
import itertools
import math
from pathlib import Path

from model import KeyPointClassifier

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model" / "keypoint_classifier"
LABELS_FILE = MODEL_DIR / "keypoint_classifier_label.csv"
MODEL_PATH = MODEL_DIR / "keypoint_classifier.tflite"


def load_labels() -> list[str]:
    with LABELS_FILE.open(encoding="utf-8-sig") as labels_file:
        return [row[0] for row in csv.reader(labels_file) if row]


def preprocess_landmarks(points: list[list[int]]) -> list[float]:
    distances = [math.dist(first, second) for first, second in itertools.combinations(points, 2)]
    scale = max(distances) if distances and max(distances) > 0 else 1.0
    return [distance / scale for distance in distances]


def build_classifier() -> KeyPointClassifier:
    return KeyPointClassifier(model_path=str(MODEL_PATH))
