"""Train an MLP on MNIST to >95% test accuracy using gradlite.

Run:
    python examples/mnist_mlp.py

A 784-256-128-10 ReLU network with Adam + standardized inputs reliably reaches
~97-98% test accuracy.  The script asserts >95% at the end.

Author: Vansh Singh
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradlite as gl  # noqa: E402
import gradlite.nn as nn  # noqa: E402
import gradlite.optim as optim  # noqa: E402
from examples.data import load_mnist  # noqa: E402
from gradlite import Tensor  # noqa: E402
from gradlite.utils import DataLoader  # noqa: E402


def build_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(784, 256, seed=1),
        nn.ReLU(),
        nn.Linear(256, 128, seed=2),
        nn.ReLU(),
        nn.Linear(128, 10, seed=3),
    )


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, batch_size: int = 1000) -> float:
    correct = 0
    for start in range(0, X.shape[0], batch_size):
        xb = Tensor(X[start : start + batch_size])
        logits = model(xb)
        preds = logits.data.argmax(axis=1)
        correct += int((preds == y[start : start + batch_size]).sum())
    return correct / X.shape[0]


def train(epochs: int = 12, batch_size: int = 128, lr: float = 1e-3, target: float = 0.95) -> float:
    print("Loading MNIST ...")
    Xtr, ytr, Xte, yte = load_mnist()
    print(f"train={Xtr.shape}  test={Xte.shape}")

    model = build_model()
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(Xtr, ytr, batch_size=batch_size, shuffle=True, seed=0)

    best = 0.0
    for epoch in range(epochs):
        t0 = time.time()
        running = 0.0
        n_batches = 0
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = gl.F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            running += loss.item()
            n_batches += 1
        test_acc = evaluate(model, Xte, yte)
        best = max(best, test_acc)
        print(
            f"epoch {epoch + 1:2d}  loss={running / n_batches:.4f}  "
            f"test_acc={test_acc:.4f}  ({time.time() - t0:.1f}s)"
        )
        if test_acc >= 0.97:  # early exit once comfortably past target
            break

    print(f"\nBest test accuracy: {best:.4f}")
    assert best > target, f"FAILED to reach {target:.2%} (got {best:.2%})"
    print(f"PASSED: reached >{target:.0%} test accuracy.")
    return best


if __name__ == "__main__":
    train()
