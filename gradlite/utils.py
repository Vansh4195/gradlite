"""Small training utilities: DataLoader, accuracy, one-hot encoding.

Author: Vansh Singh
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .tensor import Tensor


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    y = np.asarray(y).astype(np.int64).reshape(-1)
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def accuracy(logits_or_probs, y_true: np.ndarray) -> float:
    """Fraction of correct predictions (argmax vs integer labels)."""
    scores = logits_or_probs.data if isinstance(logits_or_probs, Tensor) else np.asarray(logits_or_probs)
    preds = scores.argmax(axis=1)
    y_true = np.asarray(y_true).reshape(-1)
    return float((preds == y_true).mean())


class DataLoader:
    """Yield ``(Tensor(X_batch), y_batch)`` minibatches."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 128,
        shuffle: bool = True,
        seed: int | None = None,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return (self.X.shape[0] + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[Tensor, np.ndarray]]:
        n = self.X.shape[0]
        idx = np.arange(n)
        if self.shuffle:
            self.rng.shuffle(idx)
        for start in range(0, n, self.batch_size):
            batch = idx[start : start + self.batch_size]
            yield Tensor(self.X[batch]), self.y[batch]
