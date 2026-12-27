"""CIFAR-10 and offline synthetic vision dataset loaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

CIFAR10_CLASSES = (
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


@dataclass
class VisionDataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    class_names: list[str]
    dataset_label: str


def load_cifar10_bundle(
    data_dir: str | Path = ".cache/cifar10",
    train_subset: int = 20000,
    val_subset: int = 4000,
    batch_size: int = 128,
    seed: int = 42,
) -> VisionDataBundle:
    """Load CIFAR-10 with standard normalization and balanced subsetting for fast runs."""
    from torchvision import datasets, transforms

    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    tf_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    tf_val = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    tr_full = datasets.CIFAR10(root=str(root), train=True, download=True, transform=tf_train)
    va_full = datasets.CIFAR10(root=str(root), train=False, download=True, transform=tf_val)

    rng = np.random.default_rng(seed)
    tr_idx = rng.choice(len(tr_full), size=min(train_subset, len(tr_full)), replace=False).tolist()
    va_idx = rng.choice(len(va_full), size=min(val_subset, len(va_full)), replace=False).tolist()

    return VisionDataBundle(
        train_loader=DataLoader(Subset(tr_full, tr_idx), batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(Subset(va_full, va_idx), batch_size=256, shuffle=False),
        class_names=list(CIFAR10_CLASSES),
        dataset_label=f"CIFAR-10 ({len(tr_idx)} train / {len(va_idx)} val)",
    )


def build_synthetic_vision_bundle(
    n_train: int = 800,
    n_val: int = 240,
    num_classes: int = 10,
    batch_size: int = 64,
    seed: int = 42,
) -> VisionDataBundle:
    """Deterministic class-coded 32x32 synthetic image bundle for offline CI."""
    rng = np.random.default_rng(seed)

    def _make(n: int) -> TensorDataset:
        y = rng.integers(0, num_classes, size=n)
        x = rng.normal(0.0, 0.35, size=(n, 3, 32, 32)).astype(np.float32)
        for i in range(n):
            c = int(y[i])
            ch = c % 3
            r0 = (c * 3) % 20
            c0 = (c * 5) % 20
            x[i, ch, r0 : r0 + 10, c0 : c0 + 10] += 1.8
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)))

    return VisionDataBundle(
        train_loader=DataLoader(_make(n_train), batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(_make(n_val), batch_size=128, shuffle=False),
        class_names=[f"cls_{i}" for i in range(num_classes)],
        dataset_label="Synthetic 10-Class Vision (offline CI)",
    )
