"""Train the deepfake CNN classifier.

Usage:
    python scripts/train.py --data data/raw --output models/deepfake.pt --epochs 15
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import DEFAULT_LABELS, DeepfakeFaceDataset
from src.model import DeepfakeCNN, save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/deepfake.pt"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    full = DeepfakeFaceDataset(args.data, augment=True)
    val_size = max(1, int(len(full) * args.val_frac))
    train_size = len(full) - val_size
    train_set, val_set = random_split(
        full, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_set.dataset = DeepfakeFaceDataset(args.data, augment=False)  # no aug on val

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = DeepfakeCNN(num_classes=len(DEFAULT_LABELS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    print(f"Train: {len(train_set)} | Val: {len(val_set)}")
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_set)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                total += x.size(0)
        val_acc = correct / max(1, total)
        print(f"Epoch {epoch:02d}/{args.epochs}  loss={train_loss:.4f}  val_acc={val_acc:.3f}")

        if val_acc > best_val:
            best_val = val_acc
            save_checkpoint(model, args.output, DEFAULT_LABELS)

    print(f"\nBest val accuracy: {best_val:.3f}")
    print(f"Best checkpoint saved: {args.output}")


if __name__ == "__main__":
    main()
