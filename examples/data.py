"""MNIST loading: download + cache + parse the IDX format with NumPy.

No paid APIs, no accounts.  Tries, in order:
  1. an existing ``mnist.npz`` cache (Keras format) under ~/.gradlite/mnist/
  2. the raw IDX gzip files from public mirrors (downloaded + cached)
  3. ``tensorflow.keras.datasets.mnist`` if TensorFlow happens to be installed.

Author: Vansh Singh
"""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request
from pathlib import Path

import numpy as np

CACHE_DIR = Path(os.environ.get("GRADLITE_DATA", Path.home() / ".gradlite" / "mnist"))

# Public mirrors of the standard MNIST IDX gzip files.
MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(filename: str, dest: Path) -> None:
    last_err: Exception | None = None
    for base in MIRRORS:
        url = base + filename
        try:
            print(f"  downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "gradlite/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            dest.write_bytes(data)
            return
        except Exception as exc:  # try the next mirror
            last_err = exc
            print(f"    mirror failed ({exc})")
    raise RuntimeError(f"could not download {filename} from any mirror: {last_err}")


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad image magic {magic}"
        buf = f.read(num * rows * cols)
    return np.frombuffer(buf, dtype=np.uint8).reshape(num, rows * cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad label magic {magic}"
        buf = f.read(num)
    return np.frombuffer(buf, dtype=np.uint8)


def _load_from_idx() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, fname in FILES.items():
        dest = CACHE_DIR / fname
        if not dest.exists():
            _download(fname, dest)
        paths[key] = dest
    Xtr = _read_idx_images(paths["train_images"])
    ytr = _read_idx_labels(paths["train_labels"])
    Xte = _read_idx_images(paths["test_images"])
    yte = _read_idx_labels(paths["test_labels"])
    return Xtr, ytr, Xte, yte


def _load_from_npz() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    npz = CACHE_DIR / "mnist.npz"
    if not npz.exists():
        return None
    with np.load(npz) as d:
        Xtr = d["x_train"].reshape(-1, 784)
        ytr = d["y_train"]
        Xte = d["x_test"].reshape(-1, 784)
        yte = d["y_test"]
    return Xtr, ytr, Xte, yte


def load_mnist(normalize: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(Xtr, ytr, Xte, yte)``; images flattened to ``(N, 784)`` float32."""
    cached = _load_from_npz()
    if cached is not None:
        Xtr, ytr, Xte, yte = cached
    else:
        try:
            Xtr, ytr, Xte, yte = _load_from_idx()
        except Exception as exc:
            print(f"  IDX download failed ({exc}); trying tensorflow.keras ...")
            from tensorflow.keras.datasets import mnist  # type: ignore

            (Xtr, ytr), (Xte, yte) = mnist.load_data()
            Xtr = Xtr.reshape(-1, 784)
            Xte = Xte.reshape(-1, 784)

    Xtr = Xtr.astype(np.float32)
    Xte = Xte.astype(np.float32)
    ytr = ytr.astype(np.int64).reshape(-1)
    yte = yte.astype(np.int64).reshape(-1)

    if normalize:
        Xtr /= 255.0
        Xte /= 255.0
        # standardize with the canonical MNIST mean/std
        mean, std = 0.1307, 0.3081
        Xtr = (Xtr - mean) / std
        Xte = (Xte - mean) / std

    return Xtr, ytr, Xte, yte


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_mnist()
    print("train:", Xtr.shape, ytr.shape, "test:", Xte.shape, yte.shape)
    print("pixel range:", float(Xtr.min()), "->", float(Xtr.max()))
