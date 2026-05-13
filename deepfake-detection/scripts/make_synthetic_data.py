"""Generate synthetic real/fake training images so train.py works out of the box.

Real images: smooth-ish noise patterns.
Fake images: noise with a high-frequency artifact stripe (common deepfake tell).
This is obviously not a real deepfake dataset — it exists so anyone cloning
the repo can verify the training pipeline end-to-end in seconds.

Usage:
    python scripts/make_synthetic_data.py --output data/raw --per-class 80
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _make_real(size: int, rng: np.random.Generator) -> np.ndarray:
    """A smooth, low-frequency noise image — pretends to be a 'real' face crop."""
    base = rng.normal(127, 30, size=(size // 8, size // 8, 3))
    img = cv2.resize(base, (size, size), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return np.clip(img, 0, 255).astype(np.uint8)


def _make_fake(size: int, rng: np.random.Generator) -> np.ndarray:
    """Same base but with high-frequency stripes (synthetic 'deepfake' artifact)."""
    img = _make_real(size, rng).astype(np.float32)
    # Add an obvious periodic high-frequency artifact — a classic deepfake tell
    # Real deepfakes leak high-frequency periodic noise; we exaggerate that here.
    rows = np.arange(size)[:, None, None]
    cols = np.arange(size)[None, :, None]
    stripe = np.sin(rows * 0.8) * 50 + np.sin(cols * 0.6) * 30
    img += stripe
    img += rng.normal(0, 10, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--per-class", type=int, default=80)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    for class_name, maker in [("real", _make_real), ("fake", _make_fake)]:
        out = args.output / class_name
        out.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            img = maker(args.size, rng)
            cv2.imwrite(str(out / f"{class_name}_{i:04d}.png"), img)
        print(f"Wrote {args.per_class} images to {out}")


if __name__ == "__main__":
    main()
