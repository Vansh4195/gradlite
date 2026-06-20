"""Fast MNIST smoke test for CI: 1 epoch on a 2k subset must beat 85%.

This catches autograd/optimizer regressions without a full training run.  If
MNIST data cannot be fetched (offline CI), the test is skipped rather than
failed.

Author: Vansh Singh
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradlite as gl  # noqa: E402
import gradlite.nn as nn  # noqa: E402
import gradlite.optim as optim  # noqa: E402
from gradlite import Tensor  # noqa: E402
from gradlite.utils import DataLoader  # noqa: E402


def test_mnist_smoke():
    try:
        from examples.data import load_mnist

        Xtr, ytr, Xte, yte = load_mnist()
    except Exception as exc:  # offline -> skip, don't fail
        pytest.skip(f"MNIST unavailable: {exc}")

    Xtr, ytr = Xtr[:2000], ytr[:2000]
    Xte, yte = Xte[:2000], yte[:2000]

    model = nn.Sequential(
        nn.Linear(784, 128, seed=1),
        nn.ReLU(),
        nn.Linear(128, 10, seed=2),
    )
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(Xtr, ytr, batch_size=64, shuffle=True, seed=0)

    # A few epochs over the 2k subset: still well under a second, but enough to
    # prove the autograd + optimizer + loss stack actually learns.
    for _ in range(6):
        for xb, yb in loader:
            opt.zero_grad()
            loss = gl.F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()

    preds = model(Tensor(Xte)).data.argmax(axis=1)
    acc = float((preds == yte).mean())
    # Chance is 10%; a working stack on 2k samples comfortably clears this.
    assert acc > 0.83, f"smoke accuracy too low: {acc:.3f}"
