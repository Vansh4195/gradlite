"""Broadcasting gradient correctness -- the historically buggy cases.

Author: Vansh Singh
"""

from __future__ import annotations

import numpy as np

from gradlite import Tensor


def numeric_grad(f, x, eps=1e-5):
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        orig = x[i]
        x[i] = orig + eps
        plus = f(x)
        x[i] = orig - eps
        minus = f(x)
        x[i] = orig
        grad[i] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


def test_bias_add():
    """(N, M) + (M,) -- the classic Linear-layer bias add."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 3)).astype(np.float32)
    b = rng.standard_normal((3,)).astype(np.float32)

    bt = Tensor(b, requires_grad=True)
    out = (Tensor(x) + bt).sum()
    out.backward()

    nb = numeric_grad(lambda v: (x + v).sum(), b.astype(np.float64))
    assert np.allclose(bt.grad, nb, atol=1e-3)
    # the bias grad must be summed over the batch axis -> all ones * N
    assert np.allclose(bt.grad, np.full(3, 5.0), atol=1e-3)


def test_outer_broadcast():
    """(N, 1) * (1, M) -- both operands broadcast in different axes."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4, 1)).astype(np.float32)
    c = rng.standard_normal((1, 3)).astype(np.float32)

    at = Tensor(a, requires_grad=True)
    out = (at * Tensor(c)).sum()
    out.backward()

    na = numeric_grad(lambda v: (v * c).sum(), a.astype(np.float64))
    assert at.grad.shape == a.shape
    assert np.allclose(at.grad, na, atol=1e-3)


def test_scalar_broadcast():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, 4)).astype(np.float32)
    xt = Tensor(x, requires_grad=True)
    out = (xt * 2.0 + 1.0).sum()
    out.backward()
    assert np.allclose(xt.grad, np.full_like(x, 2.0), atol=1e-4)
