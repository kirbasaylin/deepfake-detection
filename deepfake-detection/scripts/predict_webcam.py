"""Real-time face detection + deepfake classification from webcam.

Usage:
    python scripts/predict_webcam.py --model models/deepfake.pt

Press 'q' or Esc to quit.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.face_detector import FaceDetector, crop_face
from src.model import load_checkpoint, predict_proba


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, labels = load_checkpoint(args.model, device)
    print(f"Loaded model. Classes: {labels}. Device: {device}")

    detector = FaceDetector()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    last = time.time()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        faces = detector.detect(frame)

        for box in faces:
            crop = crop_face(frame, box, target_size=96)
            pred_idx, conf, _ = predict_proba(model, crop, device)
            label = labels[pred_idx]
            color = (0, 255, 80) if label == "real" else (60, 60, 255)
            cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), color, 2)
            tag = f"{label.upper()} {conf*100:.0f}%"
            cv2.rectangle(frame, (box.x1, box.y1 - 22), (box.x1 + 140, box.y1), color, -1)
            cv2.putText(frame, tag, (box.x1 + 5, box.y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 14, 10), 1, cv2.LINE_AA)

        now = time.time()
        dt = now - last
        last = now
        fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)
        cv2.putText(frame, f"{fps:4.1f} FPS  faces={len(faces)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 184, 77), 2, cv2.LINE_AA)

        cv2.imshow("Deepfake Detection — press q to quit", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
