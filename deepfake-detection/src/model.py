"""PyTorch CNN classifier for real-vs-deepfake face crops.

A compact 5-block CNN. It's small enough to train on a CPU for a portfolio
demo while still being a real convnet (not a toy MLP). Input is a 96x96 RGB
face crop; output is a 2-class softmax (real, fake).
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepfakeCNN(nn.Module):
    """Compact convnet: ~250k parameters.

    Architecture:
        Conv 3 -> 32    -> BN -> ReLU -> MaxPool
        Conv 32 -> 64   -> BN -> ReLU -> MaxPool
        Conv 64 -> 128  -> BN -> ReLU -> MaxPool
        AdaptiveAvgPool(1)
        FC 128 -> 64 -> 2
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def predict_proba(
    model: nn.Module,
    bgr_crop_uint8,
    device: torch.device,
) -> Tuple[int, float, "torch.Tensor"]:
    """Run inference on a single BGR face crop (HxWx3 uint8)."""
    import numpy as np
    # BGR -> RGB, [0,255] -> [0,1], HWC -> CHW
    rgb = bgr_crop_uint8[:, :, ::-1].astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()
    pred = int(probs.argmax().item())
    return pred, float(probs[pred].item()), probs


def save_checkpoint(model: nn.Module, path: Path, labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "labels": labels}, path)


def load_checkpoint(path: Path, device: torch.device) -> Tuple[nn.Module, list[str]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    labels = checkpoint["labels"]
    model = DeepfakeCNN(num_classes=len(labels)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, labels
