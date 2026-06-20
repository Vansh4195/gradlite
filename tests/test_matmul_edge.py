"""Matmul gradient correctness across NumPy's full ``@`` semantics.

The naive ``out.grad @ other.swapaxes(-1, -2)`` backward is only correct for the
plain 2-D @ 2-D case.  These tests pin down the trickier shapes that a real
network actually hits: batched matmul with a *shared* (broadcast) weight, fully
batched matmul, and 1-D vector operands.  All are checked against central
finite differences.

Author: Vansh Singh
"""

from __future__ import annotations

import numpy as np

from gradlite import Tensor


def _numeric_grad(f, x, eps=1e-4):
    x = x.astype(np.float64)
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    while not it.finished:
        i = it.multi_index
        o = x[i]
        x[i] = o + eps
        plus = f(x)
        x[i] = o - eps
        minus = f(x)
        x[i] = o
        grad[i] = (plus - minus) / (2 * eps)
        it.iternext()
    return grad


def test_batched_matmul_shared_weight():
    """(B, N, K) @ (K, M): the broadcast weight grad must reduce back to (K, M)."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 4, 5)).astype(np.float32)
    b = rng.standard_normal((5, 6)).astype(np.float32)

    at = Tensor(a, requires_grad=True)
    bt = Tensor(b, requires_grad=True)
    (at @ bt).sum().backward()

    assert at.grad.shape == a.shape
    assert bt.grad.shape == b.shape  # NOT (3, 5, 6)

    assert np.allclose(at.grad, _numeric_grad(lambda v: (v @ b).sum(), a), atol=1e-3)
    assert np.allclose(bt.grad, _numeric_grad(lambda v: (a @ v).sum(), b), atol=1e-3)


def test_fully_batched_matmul():
    """(B, N, K) @ (B, K, M): both operands carry the same batch axis."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal((2, 3, 4)).astype(np.float32)
    b = rng.standard_normal((2, 4, 5)).astype(np.float32)

    at = Tensor(a, requires_grad=True)
    bt = Tensor(b, requires_grad=True)
    (at @ bt).sum().backward()

    assert at.grad.shape == a.shape
    assert bt.grad.shape == b.shape
    assert np.allclose(at.grad, _numeric_grad(lambda v: (v @ b).sum(), a), atol=1e-3)
    assert np.allclose(bt.grad, _numeric_grad(lambda v: (a @ v).sum(), b), atol=1e-3)


def test_broadcast_batch_dim():
    """(B, N, K) @ (1, K, M): the size-1 batch axis on the right must be reduced."""
    rng = np.random.default_rng(2)
    a = rng.standard_normal((3, 2, 4)).astype(np.float32)
    b = rng.standard_normal((1, 4, 5)).astype(np.float32)

    bt = Tensor(b, requires_grad=True)
    (Tensor(a) @ bt).sum().backward()

    assert bt.grad.shape == b.shape  # NOT (3, 4, 5)
    assert np.allclose(bt.grad, _numeric_grad(lambda v: (a @ v).sum(), b), atol=1e-3)


def test_vector_dot():
    """(N,) @ (N,) -> scalar.  Naive swapaxes(-1, -2) crashes on a 1-D operand."""
    v = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
    w = Tensor(np.array([4.0, 5.0, 6.0]), requires_grad=True)
    out = v @ w
    assert out.shape == ()
    out.backward()
    assert np.allclose(v.grad, [4.0, 5.0, 6.0])
    assert np.allclose(w.grad, [1.0, 2.0, 3.0])


def test_vector_matrix():
    """(N,) @ (N, M) and (M, N) @ (N,): the squeezed vector axis is restored."""
    v = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    m = Tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), requires_grad=True)
    (v @ m).sum().backward()
    assert v.grad.shape == (2,)
    assert m.grad.shape == (2, 3)
    assert np.allclose(v.grad, m.data.sum(axis=1))

    v2 = Tensor(np.array([1.0, 2.0, 3.0]), requires_grad=True)
    m2 = Tensor(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), requires_grad=True)
    (m2 @ v2).sum().backward()
    assert v2.grad.shape == (3,)
    assert m2.grad.shape == (2, 3)
    assert np.allclose(v2.grad, m2.data.sum(axis=0))


def test_batched_matmul_optimizer_step_keeps_shape():
    """Regression: a wrong-shaped weight grad used to inflate p.data on step()."""
    import gradlite.optim as optim

    b = Tensor(np.ones((5, 6)), requires_grad=True)
    a = Tensor(np.random.default_rng(0).standard_normal((3, 4, 5)).astype(np.float32))
    opt = optim.SGD([b], lr=0.01)
    (a @ b).sum().backward()
    opt.step()
    assert b.data.shape == (5, 6)
