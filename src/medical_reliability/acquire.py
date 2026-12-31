"""Pinned public research datasets; no images or derived private metadata in git."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from .image_data import load_binary_npz


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    md5: str
    license: str
    max_bytes: int


def digests(path):
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            md5.update(block)
            sha.update(block)
    return {"md5": md5.hexdigest(), "sha256": sha.hexdigest(), "bytes": size}


def verify(path, source):
    result = digests(path)
    if result["md5"] != source.md5 or not 0 < result["bytes"] <= source.max_bytes:
        raise ValueError("publisher checksum or size mismatch")
    return result


def acquire(source, directory, *, local_file=None, terms_confirmed=False):
    if not terms_confirmed:
        raise ValueError("review dataset terms and explicitly confirm before acquisition")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source.filename
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / source.filename
            if local_file is not None:
                verify(local_file, source)
                shutil.copyfile(local_file, staged)
            else:
                with urlopen(source.url, timeout=60) as response, staged.open("wb") as out:
                    size = 0
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        size += len(block)
                        if size > source.max_bytes:
                            raise ValueError("download exceeds size limit")
                        out.write(block)
            verify(staged, source)
            # Atomic no-overwrite publication on the same filesystem.
            target.hardlink_to(staged)
    metadata = {"source": source.url, "license": source.license,
                "terms_confirmed": True, **verify(target, source)}
    return target, metadata


SOURCES = {
    "pneumoniamnist": Source("pneumoniamnist.npz",
        "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1",
        "28209eda62fecd6e6a2d98b1501bb15f", "CC BY 4.0", 20_000_000),
    "breastmnist": Source("breastmnist.npz",
        "https://zenodo.org/records/10519652/files/breastmnist.npz?download=1",
        "750601b1f35ba3300ea97c75c52ff8f6", "CC BY 4.0", 5_000_000),
}
EXPECTED = {"pneumoniamnist": (4708, 524, 624), "breastmnist": (546, 78, 156)}
LABELS = {"pneumoniamnist": {"0": "normal", "1": "pneumonia"},
          "breastmnist": {"0": "malignant", "1": "normal or benign"}}
SOURCES.update({
    "breastmnist-c": Source("breastmnist.zip",
        "https://zenodo.org/records/11471504/files/breastmnist.zip?download=1",
        "c755e51825c074706524ea6b2c77a10b", "CC BY 4.0", 200_000_000),
    "pneumoniamnist-c": Source("pneumoniamnist.zip",
        "https://zenodo.org/records/11471504/files/pneumoniamnist.zip?download=1",
        "c499a47a64a000b579b23920bf80a95a", "CC BY 4.0", 1_700_000_000),
})

def inspect_dataset(name, path, metadata):
    if name.endswith("-c"):
        from .medmnistc import inspect_medmnistc_zip

        info = inspect_medmnistc_zip(path, metadata["sha256"], terms_confirmed=True)
        return {"status": "verified_medmnistc_archive", **info}
    splits, _ = load_binary_npz(path, metadata["sha256"], terms_confirmed=True)
    counts = tuple(len(splits[role].labels) for role in ("train", "val", "test"))
    if counts != EXPECTED[name]:
        raise ValueError("official split counts differ")
    return {"status": "verified_image_splits", "split_counts": dict(zip(("train", "val", "test"), counts)),
            "labels": LABELS[name], "patient_grouping": "unverified; not supplied in NPZ"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(SOURCES))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--local-file", type=Path)
    parser.add_argument("--confirm-data-terms", action="store_true")
    args = parser.parse_args(argv)
    source = SOURCES[args.dataset]
    path, meta = acquire(source, args.data_dir / args.dataset, local_file=args.local_file,
                         terms_confirmed=args.confirm_data_terms)
    details = inspect_dataset(args.dataset, path, meta)
    print(json.dumps({"file": str(path), **meta, **details}, indent=2))


if __name__ == "__main__":
    main()
