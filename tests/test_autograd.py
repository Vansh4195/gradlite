"""Numerical gradient checks for every op.

We compare each op's analytic backward gradient against a central
finite-difference estimate on float64 inputs.  If these pass, the engine is
trustworthy enough to train a real network.

Author: Vansh Singh
"""

from __future__ import annotations

import numpy as np
import pytest

import gradlite as gl
from gradlite import Tensor


def numeric_grad(f, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central finite-difference gradient of scalar ``f`` at ``x``."""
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


def analytic_grad(build, x: np.ndarray) -> np.ndarray:
    t = Tensor(x.astype(np.float32), requires_grad=True)
    out = build(t)
    out.backward()
    return t.grad.astype(np.float64)


def rel_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / (np.maximum(1e-8, np.abs(a) + np.abs(b)))))


def check(build_tensor, build_numpy, x: np.ndarray, tol: float = 1e-3) -> None:
    an = analytic_grad(build_tensor, x)
    nu = numeric_grad(build_numpy, x.astype(np.float64))
    assert rel_error(an, nu) < tol, f"rel_error={rel_error(an, nu)}"


def test_add():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 3))
    c = rng.standard_normal((4, 3))
    check(lambda t: (t + Tensor(c)).sum(), lambda v: (v + c).sum(), x)


def test_mul():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, 3))
    c = rng.standard_normal((4, 3))
    check(lambda t: (t * Tensor(c)).sum(), lambda v: (v * c).sum(), x)


def test_pow():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 3))
    check(lambda t: (t**3).sum(), lambda v: (v**3).sum(), x)


def test_matmul():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((5, 4))
    w = rng.standard_normal((4, 6))
    check(lambda t: (t @ Tensor(w)).sum(), lambda v: (v @ w).sum(), x)
    # gradient w.r.t. the right operand too
    check(lambda t: (Tensor(x) @ t).sum(), lambda v: (x @ v).sum(), w)


def test_sum_mean():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((4, 5))
    check(lambda t: t.sum(), lambda v: v.sum(), x)
    check(lambda t: t.mean(), lambda v: v.mean(), x)
    check(lambda t: t.sum(axis=1).sum(), lambda v: v.sum(axis=1).sum(), x)


def test_relu():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((4, 5))
    # shift away from exactly 0 to avoid the kink
    x = np.where(np.abs(x) < 1e-2, x + 0.5, x)
    check(lambda t: t.relu().sum(), lambda v: np.maximum(v, 0).sum(), x)


def test_tanh():
    rng = np.random.default_rng(6)
    x = rng.standard_normal((4, 5))
    check(lambda t: t.tanh().sum(), lambda v: np.tanh(v).sum(), x)


def test_softmax():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 6))
    weight = rng.standard_normal((4, 6))

    def np_softmax(v):
        z = v - v.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    check(
        lambda t: (gl.F.softmax(t) * Tensor(weight)).sum(),
        lambda v: (np_softmax(v) * weight).sum(),
        x,
    )


def test_log_softmax():
    rng = np.random.default_rng(8)
    x = rng.standard_normal((4, 6))
    weight = rng.standard_normal((4, 6))

    def np_log_softmax(v):
        z = v - v.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    check(
        lambda t: (gl.F.log_softmax(t) * Tensor(weight)).sum(),
        lambda v: (np_log_softmax(v) * weight).sum(),
        x,
    )


def test_cross_entropy():
    rng = np.random.default_rng(9)
    x = rng.standard_normal((8, 5))
    targets = rng.integers(0, 5, size=8)

    def np_ce(v):
        z = v - v.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -logp[np.arange(8), targets].mean()

    check(lambda t: gl.F.cross_entropy(t, targets), np_ce, x)


def test_cross_entropy_closed_form():
    """The fused CE grad must equal (softmax - onehot) / N."""
    rng = np.random.default_rng(10)
    x = rng.standard_normal((6, 4)).astype(np.float32)
    targets = rng.integers(0, 4, size=6)

    t = Tensor(x, requires_grad=True)
    loss = gl.F.cross_entropy(t, targets)
    loss.backward()

    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    probs = e / e.sum(axis=1, keepdims=True)
    expected = probs.copy()
    expected[np.arange(6), targets] -= 1.0
    expected /= 6
    assert np.allclose(t.grad, expected, atol=1e-5)


def test_grad_accumulation():
    """A tensor consumed twice should accumulate both paths."""
    x = Tensor(np.array([2.0, 3.0]), requires_grad=True)
    y = (x * x + x).sum()  # d/dx = 2x + 1
    y.backward()
    assert np.allclose(x.grad, 2 * x.data + 1)


def test_backward_requires_scalar():
    x = Tensor(np.ones((2, 2)), requires_grad=True)
    with pytest.raises(RuntimeError):
        (x * 2).backward()


def test_reshape_transpose():
    rng = np.random.default_rng(11)
    x = rng.standard_normal((4, 6))
    w = rng.standard_normal((6, 4))
    check(lambda t: (t.reshape(6, 4) * Tensor(w)).sum(), lambda v: (v.reshape(6, 4) * w).sum(), x)
    check(lambda t: (t.T * Tensor(x.T)).sum(), lambda v: (v.T * x.T).sum(), x)
