"""Local 28x28 binary MedMNIST-format data and deterministic synthetic image fixtures.

Contract v1 is also implemented independently in Medical-AI-Reliability.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ImageSplit:
    images: np.ndarray
    labels: np.ndarray
    ids: tuple[str, ...]
    signal_masks: np.ndarray | None = None
    shortcut_masks: np.ndarray | None = None


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_splits(splits):
    """Detect exact image duplication across roles, not patient-level overlap."""
    seen = {}
    for role, split in splits.items():
        x, y = split.images, split.labels
        if (x.ndim != 3 or x.shape[1:] != (28, 28) or not len(x)
                or y.shape != (len(x),) or len(split.ids) != len(x)
                or len(set(split.ids)) != len(x) or not np.isin(y, [0, 1]).all()
                or not np.isfinite(x).all() or np.any((x < 0) | (x > 1))):
            raise ValueError("invalid binary image split")
        for image in x:
            h = hashlib.sha256(np.ascontiguousarray(image).tobytes()).digest()
            if h in seen and seen[h] != role:
                raise ValueError("identical image content crosses split")
            seen[h] = role


def load_binary_npz(path, expected_sha256, *, terms_confirmed=False):
    """Load a verified local 28x28 grayscale binary file; never download it."""
    if not terms_confirmed:
        raise ValueError("verify source dataset and terms before using this file")
    actual = file_hash(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError("dataset SHA256 mismatch")
    splits = {}
    with np.load(path, allow_pickle=False) as data:
        for role in ("train", "val", "test"):
            x, y = data[role + "_images"], data[role + "_labels"]
            if x.dtype != np.uint8 or x.ndim != 3 or x.shape[1:] != (28, 28):
                raise ValueError("expected MedMNIST-format uint8 28x28 grayscale images")
            if y.shape == (len(x), 1):
                y = y[:, 0]
            if y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
                raise ValueError("binary single-label dataset required")
            splits[role] = ImageSplit(x.astype(np.float32) / 255, y.astype(int),
                                      tuple(f"{role}-{i:06}" for i in range(len(x))))
    validate_splits(splits)
    return splits, actual


def generate_images(n, seed, role, *, shortcut_sign=1):
    """Synthetic shape classification and explicitly tagged corner shortcut."""
    if n < 2 or shortcut_sign not in {-1, 0, 1}:
        raise ValueError("invalid synthetic configuration")
    rng = np.random.default_rng(seed)
    x = rng.normal(.12, .035, (n, 28, 28))
    y = rng.permutation(np.arange(n) % 2)
    signals = np.zeros_like(x, dtype=bool)
    shortcuts = np.zeros_like(x, dtype=bool)
    yy, xx = np.indices((28, 28))
    for i, label in enumerate(y):
        cy, cx = rng.integers(12, 17, size=2)
        if label:
            mask = (yy - cy)**2 + (xx - cx)**2 <= 25
        else:
            mask = (np.abs(yy - cy) <= 1) & (np.abs(xx - cx) <= 5)
        signals[i] = mask
        x[i, mask] += .6
        shortcuts[i, 1:5, 1:5] = True
        if shortcut_sign and ((label == 1) == (shortcut_sign == 1)):
            x[i, 1:5, 1:5] += .8
        elif not shortcut_sign:
            x[i, 1:5, 1:5] += .4
    return ImageSplit(np.clip(x, 0, 1).astype(np.float32), y.astype(int),
                      tuple(f"{role}-{i:06}" for i in range(n)), signals, shortcuts)


def toy_splits(seed=41):
    out = {"train": generate_images(256, seed, "train"),
           "val": generate_images(80, seed + 1, "val"),
           "test": generate_images(80, seed + 2, "test")}
    validate_splits(out)
    return out
