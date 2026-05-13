"""Face detection using OpenCV's bundled DNN face detector.

We use OpenCV's pre-trained Caffe SSD face detector (no separate weights download
needed beyond the cv2 wheel itself, since OpenCV ships the model).
Returns face bounding boxes in absolute pixel coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class FaceBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)


class FaceDetector:
    """OpenCV Haar-cascade face detector.

    We use the Haar cascade rather than the DNN SSD because it ships with
    cv2 wheels and needs no internet download. It's slightly less accurate
    but plenty good for portfolio-scale demos.
    """

    def __init__(self, min_neighbors: int = 5, scale_factor: float = 1.1) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade at {cascade_path}")
        self._min_neighbors = min_neighbors
        self._scale_factor = scale_factor

    def detect(self, bgr_frame: np.ndarray, min_size: int = 60) -> List[FaceBox]:
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        rects = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self._scale_factor,
            minNeighbors=self._min_neighbors,
            minSize=(min_size, min_size),
        )
        return [
            FaceBox(int(x), int(y), int(x + w), int(y + h), score=1.0)
            for (x, y, w, h) in rects
        ]


def crop_face(bgr_frame: np.ndarray, box: FaceBox, target_size: int = 96,
              margin: float = 0.15) -> np.ndarray:
    """Crop a face with a small margin and resize to target_size x target_size."""
    h, w = bgr_frame.shape[:2]
    bw, bh = box.width, box.height
    mx, my = int(bw * margin), int(bh * margin)
    x1 = max(0, box.x1 - mx)
    y1 = max(0, box.y1 - my)
    x2 = min(w, box.x2 + mx)
    y2 = min(h, box.y2 + my)
    crop = bgr_frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((target_size, target_size, 3), dtype=np.uint8)
    return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
