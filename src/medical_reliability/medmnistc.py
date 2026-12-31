"""Verified local MedMNIST-C archive adapter (Zenodo 11471504 layout).

Official MedMNIST-C archives pack one ``<corruption>.npz`` per corruption (under
``<dataset>/<corruption>.npz`` or at archive root), each containing ``test_images``
and ``test_labels`` with 5 contiguous severity blocks (levels 1..5) of the test split.
Official MedMNIST-C images are 224x224; when ``target_size`` is smaller (e.g., 28 for
TinyCNN), exact integer-factor block averaging is used and recorded in metadata.
Custom synthetic corruptions are never mixed with official MedMNIST-C archives.
"""
from dataclasses import dataclass
import io
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np

from .image_data import file_hash

SEVERITIES = (1, 2, 3, 4, 5)
MAX_MEMBERS = 64
MAX_MEMBER_BYTES = 250_000_000


@dataclass(frozen=True)
class MedMNISTCCondition:
    corruption: str
    severity: int
    images: np.ndarray
    labels: np.ndarray
    source_resolution: tuple[int, int]
    eval_resolution: tuple[int, int]


def _downsample_grayscale(images: np.ndarray, target_size: int) -> np.ndarray:
    """Deterministic area-average downsampling for square grayscale batches."""
    n, h, w = images.shape
    if h == target_size and w == target_size:
        return images.astype(np.float32) / 255.0
    if h != w or h < target_size or h % target_size != 0:
        raise ValueError(
            f"unsupported MedMNIST-C resolution {(h, w)} for target_size={target_size}"
        )
    factor = h // target_size
    x = images.astype(np.float32) / 255.0
    return x.reshape(n, target_size, factor, target_size, factor).mean(axis=(2, 4))


def _safe_npz_members(zf: zipfile.ZipFile) -> list[tuple[str, zipfile.ZipInfo]]:
    members = []
    infos = [info for info in zf.infolist() if not info.is_dir()]
    if len(infos) > MAX_MEMBERS:
        raise ValueError("archive exceeds maximum member count")
    for info in infos:
        posix = PurePosixPath(info.filename)
        if posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"unsafe archive member path: {info.filename}")
        if posix.name.startswith(".") or "__MACOSX" in posix.parts:
            continue
        if posix.suffix != ".npz":
            continue
        if info.file_size <= 0 or info.file_size > MAX_MEMBER_BYTES:
            raise ValueError(f"archive member size out of bounds: {info.filename}")
        members.append((posix.stem, info))
    if not members:
        raise ValueError("no .npz corruption files found in archive")
    names = [name for name, _ in members]
    if len(set(names)) != len(names):
        raise ValueError("duplicate corruption names in archive")
    return sorted(members, key=lambda item: item[0])


def inspect_medmnistc_zip(path, expected_sha256=None, *, terms_confirmed=False) -> dict:
    """Validate archive integrity and list corruptions without loading all arrays."""
    if not terms_confirmed:
        raise ValueError("verify MedMNIST-C source terms before inspecting archive")
    actual = file_hash(path)
    if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
        raise ValueError("MedMNIST-C archive SHA256 mismatch")
    with zipfile.ZipFile(path, "r") as zf:
        members = _safe_npz_members(zf)
    return {
        "archive_sha256": actual,
        "corruptions": [name for name, _ in members],
        "n_corruptions": len(members),
        "severities": list(SEVERITIES),
    }


def load_medmnistc_zip(
    path,
    expected_sha256: str,
    expected_test_labels: np.ndarray,
    *,
    terms_confirmed: bool = False,
    target_size: int = 28,
    corruptions: tuple[str, ...] | None = None,
) -> tuple[list[MedMNISTCCondition], dict]:
    """Load verified MedMNIST-C corruption conditions aligned to clean test labels."""
    if not terms_confirmed:
        raise ValueError("verify MedMNIST-C source terms before loading archive")
    actual = file_hash(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError("MedMNIST-C archive SHA256 mismatch")
    expected_labels = np.asarray(expected_test_labels, dtype=int)
    if expected_labels.ndim != 1 or not len(expected_labels):
        raise ValueError("expected nonempty 1-D binary clean test labels")
    n_test = len(expected_labels)
    selected_set = set(corruptions) if corruptions is not None else None
    conditions: list[MedMNISTCCondition] = []
    source_resolutions: set[tuple[int, int]] = set()

    with zipfile.ZipFile(path, "r") as zf:
        members = _safe_npz_members(zf)
        available = {name for name, _ in members}
        if selected_set is not None:
            missing = sorted(selected_set - available)
            if missing:
                raise ValueError(f"requested corruptions not in archive: {missing}")
        for name, info in members:
            if selected_set is not None and name not in selected_set:
                continue
            raw = zf.read(info)
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                if "test_images" not in data or "test_labels" not in data:
                    raise ValueError(f"missing test_images/test_labels in {name}.npz")
                images = data["test_images"]
                labels = data["test_labels"]
            if images.dtype != np.uint8 or images.ndim != 3:
                raise ValueError(
                    f"expected uint8 grayscale (5*N, H, W) in {name}.npz, got {images.dtype} {images.shape}"
                )
            if labels.ndim == 2 and labels.shape[1] == 1:
                labels = labels[:, 0]
            if labels.ndim != 1 or len(images) != len(labels):
                raise ValueError(f"image/label length mismatch in {name}.npz")
            if len(images) != len(SEVERITIES) * n_test:
                raise ValueError(
                    f"expected {len(SEVERITIES) * n_test} rows (5 severities x {n_test}) in {name}.npz, got {len(images)}"
                )
            labels = labels.astype(int)
            src_res = (int(images.shape[1]), int(images.shape[2]))
            source_resolutions.add(src_res)
            for idx, severity in enumerate(SEVERITIES):
                start, end = idx * n_test, (idx + 1) * n_test
                sev_labels = labels[start:end]
                if not np.array_equal(sev_labels, expected_labels):
                    raise ValueError(
                        f"labels in {name}.npz severity {severity} do not match clean test labels"
                    )
                sev_images = _downsample_grayscale(images[start:end], target_size)
                conditions.append(
                    MedMNISTCCondition(
                        corruption=name,
                        severity=severity,
                        images=sev_images,
                        labels=sev_labels,
                        source_resolution=src_res,
                        eval_resolution=(target_size, target_size),
                    )
                )

    metadata = {
        "archive_sha256": actual,
        "archive_name": Path(path).name,
        "n_corruptions": len({c.corruption for c in conditions}),
        "corruptions": sorted({c.corruption for c in conditions}),
        "severities": list(SEVERITIES),
        "source_resolutions": [list(r) for r in sorted(source_resolutions)],
        "eval_resolution": [target_size, target_size],
        "downsampled": any(r != (target_size, target_size) for r in source_resolutions),
    }
    return conditions, metadata
