"""PyTorch Dataset for deepfake real-vs-fake classification.

Expected layout on disk:

    data/raw/
        real/
            img_001.jpg
            img_002.jpg
            ...
        fake/
            img_001.jpg
            ...

Each image is run through the face detector; the largest detected face is
cropped, resized to 96x96, and used as the model input.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_LABELS = ["real", "fake"]


def _list_class_images(root: Path) -> List[Tuple[Path, int, str]]:
    samples: List[Tuple[Path, int, str]] = []
    for class_idx, class_name in enumerate(DEFAULT_LABELS):
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        for img_path in class_dir.iterdir():
            if img_path.suffix.lower() in IMAGE_EXTS:
                samples.append((img_path, class_idx, class_name))
    return samples


class DeepfakeFaceDataset(Dataset):
    """Loads images, detects the largest face, returns a (3, 96, 96) tensor."""

    def __init__(
        self,
        root: Path,
        target_size: int = 96,
        augment: bool = False,
    ) -> None:
        from .face_detector import FaceDetector  # local import: avoids cv2 cost at module load

        self._samples = _list_class_images(Path(root))
        if not self._samples:
            raise FileNotFoundError(
                f"No images found under {root}/real and {root}/fake"
            )
        self._target = target_size
        self._augment = augment
        self._detector = FaceDetector()

    def __len__(self) -> int:
        return len(self._samples)

    def _load_face(self, img_path: Path) -> np.ndarray | None:
        from .face_detector import crop_face
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            return None
        faces = self._detector.detect(bgr)
        if not faces:
            # Fallback: center crop
            h, w = bgr.shape[:2]
            side = min(h, w)
            y, x = (h - side) // 2, (w - side) // 2
            return cv2.resize(
                bgr[y:y+side, x:x+side], (self._target, self._target),
                interpolation=cv2.INTER_AREA,
            )
        biggest = max(faces, key=lambda b: b.width * b.height)
        return crop_face(bgr, biggest, target_size=self._target)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label, _ = self._samples[idx]
        face = self._load_face(img_path)
        if face is None:
            face = np.zeros((self._target, self._target, 3), dtype=np.uint8)

        if self._augment:
            if np.random.rand() < 0.5:
                face = face[:, ::-1, :].copy()  # horizontal flip
            # small brightness jitter
            face = np.clip(
                face.astype(np.float32) * np.random.uniform(0.85, 1.15),
                0, 255,
            ).astype(np.uint8)

        # BGR -> RGB, scale to [0, 1], HWC -> CHW
        rgb = face[:, :, ::-1].astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1))
        return tensor, label
